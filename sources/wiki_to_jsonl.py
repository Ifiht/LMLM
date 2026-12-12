"""Convert the rendered-HTML article database into annotator input chunks.

Run: python sources/wiki_to_jsonl.py   (from the repo root; probes the GPU first, then runs on CPU)

Reads data/raw/enwiki-html.sqlite (sources/load_enterprise_snapshot.py; snapshot 2026-11-01), rows with status 200.
Each article becomes the plain text of its rendered prose, with no title or headings added.
Chunks grow section by section up to the largest text the annotator accepts on this GPU
(src/lmlm/annotate/context_budget.py). A section over that limit is split at paragraph boundaries;
a paragraph over the limit is dropped and logged. Chunks never join text across a dropped paragraph.

Writes:
  data/raw/enwiki-20261101.jsonl          {"id": "<page_id>_chunk<n>", "text": ...}
  data/raw/enwiki-20261101.dropped.jsonl  {"id": "<page_id>", "tokens": ..., "reason": ..., "text": ...}
  data/ids/enwiki-heldout-ids.json        chunk ids of HELDOUT_ARTICLES whole articles
"""
import gzip
import json
import math
import os
import random
import re
import sqlite3
from multiprocessing import get_context

import lxml.html
from transformers import AutoTokenizer

from lmlm.annotate.annotators import Prompt
from lmlm.annotate.context_budget import OUTPUT_TOKENS_PER_TEXT_TOKEN, budget_prompts, measure_max_model_len
from lmlm.constants import CONFIGS_DIR, DATA_DIR, ROOT_DIR

DB_PATH = os.path.join(DATA_DIR, "raw", "enwiki-html.sqlite")
OUT_PATH = os.path.join(DATA_DIR, "raw", "enwiki-20261101.jsonl")
DROPPED_PATH = os.path.join(DATA_DIR, "raw", "enwiki-20261101.dropped.jsonl")
PARTS_DIR = os.path.join(DATA_DIR, "raw", "enwiki-20261101.parts")  # per-shard output; finished shards are skipped on rerun
HELDOUT_PATH = os.path.join(DATA_DIR, "ids", "enwiki-heldout-ids.json")
MODEL_PATH = os.path.join(ROOT_DIR, "..", "weights", "LMLM-Annotator")
PROMPT_ID = "llama-v6.1"
HELDOUT_ARTICLES = 1000  # the authors' test set size (dwiki-test1k)
SHARDS = 512  # rowid ranges of the database, one worker task each (~14k articles)
SEP = "\n\n"
# wozniak: half the logical CPUs bounds memory (one tokenizer and one parsed article per worker).
# Upgrade path: raise it if RAM allows.
WORKERS = max(1, os.cpu_count() // 2)

# Wikipedia's standard appendix sections (MOS:LAYOUT): citation and link lists, not article prose.
APPENDIX_HEADINGS = {"references", "notes", "footnotes", "citations", "sources", "bibliography",
                     "further reading", "external links", "see also", "notes and references"}
HEADINGS = {"h2", "h3", "h4", "h5", "h6"}
LISTS = {"ul", "ol", "dl"}
# Block content of a section is kept only when it is prose: paragraphs, quotes, and plain lists (lists with a
# class are galleries, portals, or navigation). Everything else (infoboxes, tables, figures, navboxes, hatnotes,
# reference lists, maintenance boxes) is dropped.
# wozniak: tables are dropped whole; their facts are lost. Upgrade path: render rows as sentences.
SKIP_TAGS = {"style", "link", "meta", "script", "figure", "table"}
# Inline: footnote markers (mw-ref; reference also covers {{rp}} page locators such as ": 12") and print-hidden
# maintenance tags ([citation needed], [zh]); ForceAgeToShow is an age shown on screen, so it stays.
SKIP_CLASSES = {"mw-ref", "reference", "noprint", "mw-empty-elt"}
WHITESPACE = re.compile(r"[ \t\n\r\f]+")  # HTML's collapsible whitespace; no-break spaces are text


def _hidden(el):
    classes = set((el.get("class") or "").split())
    return (el.tag in SKIP_TAGS or "display:none" in (el.get("style") or "").replace(" ", "")
            or (classes & SKIP_CLASSES and "ForceAgeToShow" not in classes))


# Module-level recursion: a nested function that calls itself is a reference cycle, which pins the element it
# captures (and its whole libxml2 document) until a full GC; workers grew to GBs that way.
def _walk(e, root, out):
    """Append the rendered text of e to out; root's own list tag is walked, nested lists are left to _paragraphs."""
    if e.tag == "br":
        out.append("\0")
    elif e.tag == "math":
        # wozniak: TeX source (alttext) stands in for the rendered formula, e.g. "{\displaystyle x^{2}}".
        out.append(e.get("alttext") or "")
    elif isinstance(e.tag, str) and not _hidden(e) and (e is root or e.tag not in LISTS):
        out.append(e.text or "")
        for child in e:
            _walk(child, root, out)
            out.append(child.tail or "")


def _text(el):
    """Rendered text of an element. Nested lists are left to _paragraphs; <br> starts a new line."""
    out = []
    _walk(el, el, out)
    lines = (WHITESPACE.sub(" ", line).strip() for line in "".join(out).split("\0"))
    return "\n".join(line for line in lines if line)


def _paragraphs(container):
    """Prose paragraphs among the direct children of a section (or a quote or column wrapper)."""
    for el in container:
        if not isinstance(el.tag, str) or el.tag == "section" or el.tag in HEADINGS or _hidden(el):
            continue
        classes = (el.get("class") or "").split()
        if el.tag == "p":
            yield _text(el)
        elif el.tag in LISTS and not classes:
            yield "\n".join(t for li in el.iter("li", "dt", "dd") if not _hidden(li) and (t := _text(li)))
        elif el.tag == "blockquote":
            if any(isinstance(c.tag, str) and c.tag in ("p", "div") for c in el):
                yield from (_text(c) for c in el if isinstance(c.tag, str) and not _hidden(c))  # quote, then attribution
            else:
                yield _text(el)
        elif el.tag == "div" and "div-col" in classes:
            yield from _paragraphs(el)


def _visit(section, result):
    """Append the paragraphs of section and of its subsections, in order, to result."""
    first = next((c for c in section if isinstance(c.tag, str)), None)
    if first is not None and first.tag in HEADINGS and _text(first).lower() in APPENDIX_HEADINGS:
        return  # with its subsections
    if paragraphs := [p for p in _paragraphs(section) if p]:
        result.append(paragraphs)
    for child in section:
        if child.tag == "section":
            _visit(child, result)


def sections(html):
    """Plain-text paragraphs of each section of an article, appendix sections and headings removed."""
    result = []
    for section in lxml.html.document_fromstring(html).body:
        if section.tag == "section":
            _visit(section, result)
    return result


def chunk_article(article_sections, n_tokens, fits):
    """Pack sections into chunks no larger than fits() allows.

    article_sections: list of sections, each a list of paragraphs. n_tokens(text) counts tokens;
    fits(n) says whether a chunk of n tokens is accepted. Returns (chunks, dropped), dropped being
    (paragraph, tokens) pairs. A section that does not fit whole contributes its paragraphs one by one.
    """
    sep_tokens = n_tokens(SEP)
    chunks, dropped, current, current_tokens = [], [], [], 0

    def flush():
        nonlocal current, current_tokens
        if current:
            chunks.append(SEP.join(current))
        current, current_tokens = [], 0

    for paragraphs in article_sections:
        whole = SEP.join(paragraphs)
        whole_tokens = n_tokens(whole)
        units = [(whole, whole_tokens)] if fits(whole_tokens) else [(p, n_tokens(p)) for p in paragraphs]
        for text, tokens in units:
            if not fits(tokens):
                flush()  # keep chunks contiguous: no chunk spans a dropped paragraph
                dropped.append((text, tokens))
            elif current and fits(current_tokens + sep_tokens + tokens):
                current.append(text)
                current_tokens += sep_tokens + tokens
            else:
                flush()
                current, current_tokens = [text], tokens
    flush()
    return chunks, dropped


def iter_articles(db_path, first_rowid, last_rowid):
    """(page_id, html) for every served article in a rowid range of the database."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute("SELECT page_id, html FROM pages WHERE rowid BETWEEN ? AND ? AND status = 200",
                      (first_rowid, last_rowid))
    for page_id, html in rows:
        yield str(page_id), gzip.decompress(html).decode()
    db.close()


_worker = {}


def _init_worker(max_model_len):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompt = Prompt(PROMPT_ID)
    empty = tokenizer.apply_chat_template(prompt(""), tokenize=False, add_generation_prompt=True)
    overhead = len(tokenizer.encode(empty.removeprefix(tokenizer.bos_token)))
    # Estimate of budget_prompts' test (context_budget.py), for packing; each chunk is then checked exactly.
    _worker.update(tokenizer=tokenizer, prompt=prompt, max_model_len=max_model_len, fits=lambda n:
                   overhead + n + math.ceil(OUTPUT_TOKENS_PER_TEXT_TOKEN * n) <= max_model_len)


def _convert_shard(shard):
    """Write one rowid range's chunks and drops to PARTS_DIR. Returns [(page_id, n_chunks)]."""
    name, first_rowid, last_rowid = shard
    out, drop, index = (os.path.join(PARTS_DIR, f"{name}.{k}") for k in ("jsonl", "dropped.jsonl", "index.json"))
    if os.path.exists(index):
        with open(index) as f:
            return [tuple(a) for a in json.load(f)]  # JSON reads tuples back as lists
    tokenizer, prompt, max_model_len, fits = (_worker[k] for k in ("tokenizer", "prompt", "max_model_len", "fits"))
    n_tokens = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    articles = []
    with open(out + ".tmp", "w") as fo, open(drop + ".tmp", "w") as fd:
        for page_id, html in iter_articles(DB_PATH, first_rowid, last_rowid):
            chunks, dropped = chunk_article(sections(html), n_tokens, fits)
            kept, rejected = budget_prompts(chunks, tokenizer, prompt, max_model_len)
            for d in rejected:
                dropped.append((chunks[d["index"]], n_tokens(chunks[d["index"]])))
            for text, tokens in dropped:
                fd.write(json.dumps({"id": page_id, "tokens": tokens, "reason":
                                     "prompt plus expected output exceeds max_model_len", "text": text}) + "\n")
            for n, (i, _, _) in enumerate(kept):
                fo.write(json.dumps({"id": f"{page_id}_chunk{n}", "text": chunks[i]}) + "\n")
            if kept:
                articles.append((page_id, len(kept)))
    os.replace(out + ".tmp", out)
    os.replace(drop + ".tmp", drop)
    with open(index, "w") as f:  # written last: marks the shard finished
        json.dump(articles, f)
    print(f"{name}: {len(articles)} articles")
    return articles


def main():
    with open(os.path.join(CONFIGS_DIR, "llama", "default.json")) as f:
        max_model_len = measure_max_model_len(MODEL_PATH, json.load(f)["llm"])
    os.makedirs(PARTS_DIR, exist_ok=True)
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    last = db.execute("SELECT MAX(rowid) FROM pages").fetchone()[0]
    db.close()
    size = math.ceil(last / SHARDS)
    shards = [(f"shard{i:04d}", i * size + 1, (i + 1) * size) for i in range(SHARDS)]
    with get_context("spawn").Pool(WORKERS, _init_worker, (max_model_len,)) as pool:
        per_shard = pool.map(_convert_shard, shards, chunksize=1)

    for final, suffix in ((OUT_PATH, "jsonl"), (DROPPED_PATH, "dropped.jsonl")):
        with open(final, "wb") as fo:
            for name, _, _ in shards:
                with open(os.path.join(PARTS_DIR, f"{name}.{suffix}"), "rb") as fi:
                    while block := fi.read(1 << 24):
                        fo.write(block)

    articles = [a for shard_articles in per_shard for a in shard_articles]
    heldout = random.Random(0).sample(sorted(articles), HELDOUT_ARTICLES)
    with open(HELDOUT_PATH, "w") as f:
        json.dump([f"{page_id}_chunk{n}" for page_id, n_chunks in heldout for n in range(n_chunks)], f, indent=4)

    for name, _, _ in shards:
        for suffix in ("jsonl", "dropped.jsonl", "index.json"):
            os.remove(os.path.join(PARTS_DIR, f"{name}.{suffix}"))
    os.rmdir(PARTS_DIR)
    print(f"{len(articles)} articles, {sum(n for _, n in articles)} chunks -> {OUT_PATH}; "
          f"{HELDOUT_ARTICLES} held-out articles -> {HELDOUT_PATH}")


if __name__ == "__main__":
    main()
