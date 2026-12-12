# Choose the base model for the new annotator. Nothing is trained; every candidate annotates the same documents.
# Run:        python experiment/annotate/select_annotator.py            (all models, then table)
#             Rerunning skips finished models. Keep other GPU jobs (llama-server) off meanwhile.
# Smoke test: add --limit 4 --out DIR   (4 documents per set)
# Self-check: add --check               (no GPU)
# Results:    output/eval/annotator_select/RESULTS.md
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
WEIGHTS = os.path.join(os.path.dirname(ROOT), "weights")
PILOT = os.path.join(ROOT, "output/annotation/enwiki-train-pilot1k_llama-LMLM-Annotator_llama-v6.1.json")
CORPUS_CHUNKS = 7_394_637
BANDS = (0, 500, 1500, 4000, 10**9)  # chunk length in Llama tokens
MAX_MODEL_LEN, MAX_TOKENS = 16384, 8192
RUN_CAP_S = 9000  # granite holds only ~25k tokens of KV cache, so it runs few documents at once

NO_THINK = {"enable_thinking": False}
TEXT_ONLY = {"language_model_only": True}
# name: (weights to run, vLLM arguments, chat template arguments, weights to fine-tune)
# gpt-oss-20b is out: no stock way to fine-tune it here.
MODELS = {
    "Llama-3.1-8B-Instruct": ("Llama-3.1-8B-Instruct", {}, {}, "Llama-3.1-8B-Instruct"),
    "Molmo2-8B": ("Molmo2-8B", {**TEXT_ONLY, "trust_remote_code": True}, {}, "Molmo2-8B"),  # vLLM needs the config code shipped with it
    "granite-4.2-8b": ("granite-4.2-8b", {}, NO_THINK, "granite-4.2-8b"),
    "Qwen3.5-9B": ("Qwen3.5-9B", TEXT_ONLY, NO_THINK, "Qwen3.5-9B"),
    "Ministral-3-8B": ("Ministral-3-8B-Instruct-2512",
                       {f"{k}": "mistral" for k in ("tokenizer_mode", "config_format", "load_format")},
                       None, "Ministral-3-8B-Instruct-2512"),
    "gemma-4-12B": ("gemma-4-12B-it-qat-w4a16-ct", TEXT_ONLY, NO_THINK, "gemma-4-12B-it"),
    "gemma-3-12b": ("gemma-3-12b-it-quantized.w4a16", TEXT_ONLY, {}, "gemma-3-12b-it"),
}

LOOKUP = re.compile(r"\[dblookup\('(.*?)',\s*'(.*?)'\)\s*->\s*(.*?)\]\s?")
INSTRUCTIONS = """You are a knowledge base construction expert. Extract every entity-based atomic fact from the passage, from its first sentence to its last.

Write one fact per line, in the order the facts appear in the passage, exactly in this format:
entity | relationship | value | quote

- entity: the full name of the person, organization, place, work or thing.
- relationship: a specific, reusable label. Never vague ("Year") and never a repeat of the value.
- value: concise, and copied word for word from the passage.
- quote: 4 to 10 consecutive words copied word for word from the passage, containing the value. It marks the exact spot.

Write only these lines: no introduction, numbering, headings or comments."""

# Near-pure lists (alumni awards, frequency table): they hit the output limit, so their scores measure length. Not scored.
LIST_CHUNKS = {"38545576_chunk3", "160501_chunk0"}


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["examples"] if isinstance(d, dict) else d


def save(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def inline_triplets(annotated):
    return [(m[1].replace("\\'", "'"), m[2].replace("\\'", "'"), m[3]) for m in LOOKUP.finditer(annotated)]


# ---------------------------------------------------------------- prompt
def few_shots():
    """GPT-4o annotations of SQuAD paragraphs, converted to the line format; lookups whose value is not verbatim are left out."""
    shots = []
    squad = load(os.path.join(DATA, "squad-train1k_chatgpt_gpt4o-v7.1_cleaned.json"))
    for i in (597, 249, 845):
        annotated = squad[i]["annotated_text"]
        plain, lines = LOOKUP.sub("", annotated), []
        for m in LOOKUP.finditer(annotated):
            start = plain.find(m[3], len(LOOKUP.sub("", annotated[:m.start()])))
            if start < 0:
                continue
            left = max((x.start() for x in list(re.finditer(r"\S+", plain[:start]))[-3:][:1]), default=start)
            right = re.match(r"\S*(?:\s+\S+){0,2}", plain[start + len(m[3]):]).end() + start + len(m[3])
            lines.append(" | ".join((m[1], m[2], m[3], plain[left:right].replace("\n", " "))))
        shots.append((plain, "\n".join(lines)))
    return shots


def messages(text, shots):
    """One message, not a multi-turn chat: as chat turns, models copied facts from the example passages into their answers."""
    examples = "".join(f"\n\n### Example passage\n{p}\n\n### Example output\n{a}" for p, a in shots)
    return [{"role": "user", "content": INSTRUCTIONS + examples +
             "\n\n### Your passage (extract facts from this one only)\n" + text}]


# ---------------------------------------------------------------- parsing and placement
def one_space(s):  # one character for one, so offsets stay valid; Wikipedia writes "16\xa0km"
    return re.sub(r"\s", " ", s)


def parse(output):
    output = output.rsplit("</think>", 1)[-1]
    rows, seen = [], set()
    for line in output.splitlines():
        row = tuple(p.strip() for p in line.strip().strip("|").split("|"))
        if len(row) in (3, 4) and all(row[:3]) and row[:3] not in seen:
            seen.add(row[:3])
            rows.append(row if len(row) == 4 else row + ("",))
    return rows


def spots(text, s):
    """Where s occurs in text as whole words."""
    return [m.start() for m in re.finditer(r"(?<!\w)" + re.escape(s) + r"(?!\w)", text)] if s else []


def place(text, row):
    """Offset where the lookup goes, or None if the spot is missing or ambiguous."""
    text, value, quote = one_space(text), one_space(row[2]), one_space(row[3]).strip(" \"'“”.…,;:")
    q = spots(text, quote)
    if len(q) == 1:
        v = spots(quote, value)
        if len(v) == 1:
            return q[0] + v[0]
    v = spots(text, value)
    return v[0] if len(v) == 1 else None


# ---------------------------------------------------------------- scoring
def words(s):
    return re.findall(r"\w+", s.lower())


def token_f1(a, b):
    a, b = Counter(words(a)), Counter(words(b))
    n = sum((a & b).values())
    return 2 * n / (sum(a.values()) + sum(b.values())) if n else 0.0


def matches(pred, gold):
    """One-to-one (pred, gold) index pairs whose entity and value both reach token F1 0.5, best pairs first. Relations are not scored."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            e, v = token_f1(p[0], g[0]), token_f1(p[2], g[2])
            if e >= 0.5 and v >= 0.5:
                pairs.append((e + v, i, j))
    used_p, used_g, kept = set(), set(), []
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_p and j not in used_g:
            used_p.add(i), used_g.add(j), kept.append((i, j))
    return kept


def prf(docs):
    """Mean over documents, so one long list cannot outweigh the rest. docs: [(predicted, gold)]."""
    p, r, f = [], [], []
    for pred, gold in docs:
        n = len(matches(pred, gold))
        p.append(n / len(pred) if pred else 0.0)
        r.append(n / len(gold))
        f.append(2 * n / (len(pred) + len(gold)))
    return [sum(x) / len(x) for x in (p, r, f)]


# ---------------------------------------------------------------- documents
def documents():
    """Fixed sets, in fixed order: {set: [{id, text, gold or None}]}."""
    cache = os.path.join(DATA, "annotator-select-docs.json")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(WEIGHTS, "Llama-3.1-8B-Instruct"))
    gold = load(os.path.join(DATA, "dwiki-eval100_chatgpt_gpt4o-v7.1_cleaned.json"))
    sets = {"short": [{"id": str(e["original_dataset_ids"]), "text": e["text"],
                       "gold": inline_triplets(e["annotated_text"])} for e in gold]}
    long_gold = {e["original_dataset_ids"]: e["triplets"]
                 for e in load(os.path.join(DATA, "annotator-select-long12_claude.json"))}
    pilot = load(PILOT)
    sizes = [len(tok.encode(e["text"], add_special_tokens=False)) for e in pilot]
    rng = random.Random(0)
    for b, (lo, hi) in enumerate(zip(BANDS, BANDS[1:])):
        band = [e for e, n in zip(pilot, sizes) if lo <= n < hi]
        must = [e for e in band if e["original_dataset_ids"] in long_gold]
        rest = [e for e in band if e["original_dataset_ids"] not in long_gold]
        pick = must + rng.sample(rest, min(50, len(band)) - len(must))
        sets[f"band{b}"] = [{"id": e["original_dataset_ids"], "text": e["text"], "share": len(band) / len(pilot),
                             "gold": long_gold.get(e["original_dataset_ids"])} for e in pick]
    save(cache, sets)
    return sets


# ---------------------------------------------------------------- one model, own process
def run_model(name, out, limit):
    from vllm import LLM, SamplingParams
    path, llm_args, template_args, _ = MODELS[name]
    sets, shots = documents(), few_shots()
    t = time.time()
    llm = LLM(model=os.path.join(WEIGHTS, path), max_model_len=MAX_MODEL_LEN, max_num_seqs=40,
              gpu_memory_utilization=0.92, seed=0, **llm_args)
    result = {"model": name, "load_s": time.time() - t, "sets": {}, "complete": False}
    params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
    for s, docs in sets.items():
        docs = docs[:limit]
        t = time.time()
        # A prompt that does not fit raises here; nothing is silently truncated.
        outs = llm.chat([messages(d["text"], shots) for d in docs], params,
                        **({"chat_template_kwargs": template_args} if template_args else {}))
        seconds = time.time() - t
        result["sets"][s] = {"seconds": seconds, "outputs": [
            {"id": d["id"], "output": o.outputs[0].text, "tokens": len(o.outputs[0].token_ids),
             "prompt_tokens": len(o.prompt_token_ids), "cut_off": o.outputs[0].finish_reason == "length"} for d, o in zip(docs, outs)]}
        save(os.path.join(out, name + ".json"), result)
    result["complete"] = True
    save(os.path.join(out, name + ".json"), result)


# ---------------------------------------------------------------- for training the winner later
# Training must copy output/eval/annotator_viability/tune*.py, or it may not fit: 4-bit base, no prepare_model_for_kbit_training,
# loss on the last 2048 tokens. Three models need a step of their own, also in that folder: Ministral trains on rescaled weights
# (dequant.py), gemma-4 on unpacked ones (unpack.py), and Molmo2's adapter is repacked for vLLM (repack.py).
def lora_targets(model):
    """The language model's linear layers. Training must use this too: memory was measured on it, and vLLM serves it."""
    import torch
    skip = re.compile(r"vision|visual|audio|image|multi_modal|projector|connector|lm_head|embed|router|vit")
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not skip.search(n)]


# ---------------------------------------------------------------- results
def evaluate(result, sets, limit):
    short, long, n_rows, placed, verbatim, tail, cut, per_chunk = [], [], 0, 0, 0, [], 0, 0.0
    for s, r in result["sets"].items():
        docs = {d["id"]: d for d in sets[s][:limit]}
        for o in r["outputs"]:
            d, rows = docs[o["id"]], parse(o["output"])
            if d["gold"] and d["id"] not in LIST_CHUNKS:
                (short if s == "short" else long).append((rows, d["gold"]))
            at = [place(d["text"], row) for row in rows]
            cut += o["cut_off"]
            if d["id"] not in LIST_CHUNKS:
                n_rows += len(rows)
                placed += sum(a is not None for a in at)
                verbatim += sum(one_space(row[2]) in one_space(d["text"]) for row in rows)
            if s in ("band2", "band3"):  # chunks of 1500+ tokens
                tail.append(any(a is not None and a >= 0.75 * len(d["text"]) for a in at))
        if s != "short":
            per_chunk += next(iter(docs.values()))["share"] * r["seconds"] / len(r["outputs"])
    return {"short": prf(short), "long": prf(long) if long else [0, 0, 0], "placed": placed / max(n_rows, 1),
            "not_verbatim": 1 - verbatim / max(n_rows, 1), "tail": sum(tail) / max(len(tail), 1), "cut": cut,
            "days": per_chunk * CORPUS_CHUNKS / 86400}


def yardstick(sets):
    """The shipped annotator's saved annotations of the same documents, where they exist."""
    old = {e["text"]: e for e in load(os.path.join(DATA, "dwiki-eval1k_annotator_llama-v6.1_cleaned.json"))}
    pilot = {e["original_dataset_ids"]: e for e in load(PILOT)}
    short = [(inline_triplets(old[d["text"]]["annotated_text"]), d["gold"]) for d in sets["short"] if d["text"] in old]
    long = [(inline_triplets(pilot[d["id"]]["annotated_text"]), d["gold"])
            for b in ("band2", "band3") for d in sets[b] if d["gold"] and d["id"] not in LIST_CHUNKS]
    return prf(short), prf(long), len(short)


def ranked(out, sets, limit):
    done = []
    for name in MODELS:
        path = os.path.join(out, name + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                result = json.load(f)
            if result["complete"]:
                done.append((name, evaluate(result, sets, limit), result))
    return sorted(done, key=lambda x: -(x[1]["short"][2] + x[1]["long"][2]))


def report(out, sets, limit, failures):
    rows = ranked(out, sets, limit)
    old_short, old_long, n = yardstick(sets)
    pct = lambda x: f"{100 * x:.0f}%"
    lines = ["# Annotator selection", "",
             "Ranked by the mean of long F1 and short F1. P/R/F1 are means over documents.",
             "Short = 75 GPT-4o-annotated documents. Long = 12 pilot chunks of 1500+ tokens annotated by Claude: one opinion,"
             " and only large differences count.",
             "Every candidate was first tuned on this GPU and its tuned version run in vLLM. That is not the same as being trainable"
             " by src/lmlm/training/finetune.py, which only handles Llama 3.",
             "Accuracy is before fine-tuning, so the order could change after it. Days are for the untuned model: use them to compare,"
             " not as a promise.",
             "gemma-4 was the hardest to tune: unstable until it got its chat format, a lower learning rate (1e-4) and gradient clipping.", "",
             "| Model | Long P/R/F1 | Short P/R/F1 | Placeable | Value not verbatim | Long chunks with a lookup in the last quarter"
             " | Cut off | Days for corpus |", "|---|---|---|---|---|---|---|---|"]
    f3 = lambda x: " / ".join(pct(v) for v in x)
    for name, e, _ in rows:
        lines.append(f"| {name} | {f3(e['long'])} | {f3(e['short'])} | {pct(e['placed'])} | {pct(e['not_verbatim'])} | "
                     f"{pct(e['tail'])} | {e['cut']} | {e['days']:.1f} |")
    lines.append(f"| *shipped annotator* | {f3(old_long)} | {f3(old_short)} (on {n} docs) | | | | | |")
    missing = [m for m in MODELS if m not in [r[0] for r in rows]]
    if missing:
        lines += ["", "## Not ranked"] + [f"- {m}: {failures.get(m, 'not run')}" for m in missing]
    if rows:
        texts = {d["id"]: d["text"] for docs in sets.values() for d in docs}
        for s, i in (("short", 0), ("band1", 0), ("band2", 0)):
            doc = rows[0][2]["sets"][s]["outputs"][i]["id"]
            lines += ["", f"## Sample {doc}", "", "> " + texts[doc][:1200].replace("\n", "\n> ")]
            for name, _, result in rows:
                o = next(o for o in result["sets"][s]["outputs"] if o["id"] == doc)
                lines += ["", f"**{name}**", "```", *o["output"].strip().splitlines()[:12], "```"]
    path = os.path.join(out, "RESULTS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------- unattended driver
def wait_for_gpu():
    for _ in range(40):
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        if used.isdigit() and int(used) < 1500:
            return True
        time.sleep(15)
    return False


def child(extra, log, cap):
    """Run this script for one model; returns '' or why it failed. Only ever sends a plain terminate, to its own child."""
    if not wait_for_gpu():
        return "GPU was in use for 10 minutes"
    # In-process engine: terminating the child frees the GPU, with no orphaned worker.
    env = {**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "HF_HUB_OFFLINE": "1"}
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), *extra], stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            code = p.wait(timeout=cap)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                print(f"!!! process {p.pid} ignored terminate and may still hold the GPU: stop it by hand, then rerun", flush=True)
            return f"incomplete: passed the {cap // 60}-minute cap"
        except KeyboardInterrupt:
            p.terminate()
            raise
    return "" if code == 0 else f"failed, see {log}"


def drive(out, limit):
    os.makedirs(out, exist_ok=True)
    sets, failures = documents(), {}
    for name in MODELS:
        if any(r[0] == name for r in ranked(out, sets, limit)):
            continue
        print(time.strftime("%H:%M"), "running", name, flush=True)
        failures[name] = child(["--model", name, "--out", out] + (["--limit", str(limit)] if limit else []),
                               os.path.join(out, name + ".log"), RUN_CAP_S)
        print(time.strftime("%H:%M"), name, failures[name] or "done", flush=True)
        report(out, sets, limit, failures)
    print("Results:", report(out, sets, limit, failures))


def check():
    text = "Ann was born in Rome. Rome is old. It is 16\xa0km wide."
    assert place(text, ("Rome", "Age", "old", "Rome is old")) == text.index("old")
    assert place(text, ("Ann", "Born", "Rome", "born in Rome.")) == text.index("Rome")  # quote decides between two
    assert place(text, ("Ann", "Born", "Rome", "")) is None                              # ambiguous
    assert place(text, ("Rome", "Width", "16 km", "It is 16 km")) == text.index("16")    # non-breaking space
    assert place(text, ("Rome", "Width", "20 km", "It is 20 km")) is None
    assert parse("Here you go:\na | b | c | d\na | b | c | d\na | b") == [("a", "b", "c", "d")]
    assert parse("| a | b | c | d |") == [("a", "b", "c", "d")]                          # stray outer pipes
    gold = [("Ann Lee", "Born", "Rome"), ("Ann Lee", "Died", "1990")]
    assert prf([(gold, gold)]) == [1, 1, 1] and prf([([], gold)]) == [0, 0, 0]
    assert len(matches([gold[0], gold[0]], gold)) == 1                                       # a gold fact counts once
    for passage, answer in few_shots():                                                  # examples obey their own rules
        rows = parse(answer)
        assert len(rows) >= 5 and all(place(passage, r) is not None for r in rows), answer
    sets = documents()
    assert sum(len(d) for d in sets.values()) == 75 + 178 and sum(bool(d["gold"]) for s, v in sets.items() if s != "short" for d in v) == 14
    print("ok;", {s: len(v) for s, v in sets.items()}, "shipped annotator (short, long, n):", yardstick(sets))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=os.path.join(ROOT, "output/eval/annotator_select"))
    a.add_argument("--limit", type=int)
    a.add_argument("--check", action="store_true")
    a.add_argument("--model", choices=MODELS)
    a = a.parse_args()
    if a.check:
        check()
    elif a.model:
        run_model(a.model, a.out, a.limit)
    else:
        drive(a.out, a.limit)
