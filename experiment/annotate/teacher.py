# Teacher data for fine-tuning the annotator: Claude annotates corpus chunks in the selection run's line format.
# Run in a shell that has ANTHROPIC_API_KEY (zsh -ic); the key is never written anywhere.
#   python experiment/annotate/teacher.py sample      pick candidate chunks by length band (no API)
#   python experiment/annotate/teacher.py probe       5 normal-price calls: real cost per band, output check
#   python experiment/annotate/teacher.py submit      size the job to the budget, submit Message Batches
#   python experiment/annotate/teacher.py collect     wait for the batches, write the teacher file
# Output: data/teacher/claude-opus-5-5.json  {"examples": [{id, text, band, rows, output, stop, usage}]}
import argparse
import json
import os
import random
import sys
import time

import select_annotator as sa

DIR = os.path.join(sa.DATA, "teacher")
SAMPLE, PROBE, BATCHES, OUT = (os.path.join(DIR, f) for f in ("sample.json", "probe.json", "batches.json", "claude-opus-5-5.json"))
CORPUS = os.path.join(sa.DATA, "raw", "enwiki-20261101.jsonl")
MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4e-6, 20e-6  # $/token, normal price; batches cost half
CAP = 39.99  # hard limit on total spend, probe included
TARGET = 39.0  # aim here: output length varies, and a batch cut off by the cap is money spent on nothing
MIX = {"band0": 0.45, "band1": 0.32, "band2": 0.23}  # long chunks over-represented: they are the hard part
BAND2_MAX = 3000  # Llama tokens: longer chunks plus their answer exceed the 8192 tokens one training step fits (probe.json)
MARGIN = 1.4  # per-band cost comes from one or two probe calls
BAND3_MAX = 6000  # Llama tokens; longer chunks would not fit one training step (memory measured at 8192 total)


def params(text, llama_tokens):
    # Output is about 1.2x the chunk in this line format (gemma-4 in the selection run), plus thinking. A ceiling scaled
    # to the chunk stops a runaway answer from costing up to 32k tokens, without cutting off long chunks.
    return {"model": MODEL, "max_tokens": min(16000, 2000 + 2 * llama_tokens), "output_config": {"effort": "low"},
            "messages": sa.messages(text, sa.few_shots())}


def cost(usage, batch):
    c = (usage["input_tokens"] + usage.get("cache_creation_input_tokens", 0) * 1.25
         + usage.get("cache_read_input_tokens", 0) * 0.1) * PRICE_IN + usage["output_tokens"] * PRICE_OUT
    return c / 2 if batch else c


def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def text_of(msg):
    return "".join(b.text for b in msg.content if b.type == "text")


def sample():
    """Random corpus chunks per band, excluding held-out articles and every document of the selection run."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(sa.WEIGHTS, "Llama-3.1-8B-Instruct"))
    with open(os.path.join(sa.DATA, "ids", "enwiki-heldout-ids.json")) as f:
        banned = set(json.load(f))
    banned |= {d["id"] for docs in sa.documents().values() for d in docs}
    banned = {i.split("_chunk")[0] for i in banned}  # by article: the short set's ids are bare article ids
    want = {b: int(3000 * m) for b, m in MIX.items()}  # more than needed: the budget decides how many are used
    got, size, rng = {b: [] for b in MIX}, os.path.getsize(CORPUS), random.Random(0)
    seen = set()
    with open(CORPUS, "rb") as f:
        while any(len(got[b]) < want[b] for b in MIX):
            f.seek(rng.randrange(size)); f.readline()
            line = f.readline()
            if not line:
                continue
            e = json.loads(line)
            if e["id"].split("_chunk")[0] in banned or e["id"] in seen:
                continue
            seen.add(e["id"])
            n = len(tok.encode(e["text"], add_special_tokens=False))
            b = next(f"band{i}" for i, hi in enumerate(sa.BANDS[1:]) if n < hi)
            if b == "band3" and n > BAND3_MAX:
                continue
            if len(got[b]) < want[b]:
                got[b].append({"id": e["id"], "text": e["text"], "band": b, "llama_tokens": n})
    sa.save(SAMPLE, got)
    print({b: len(v) for b, v in got.items()}, "->", SAMPLE)


def probe():
    """One normal-price call per band (two for band3): measured cost, and whether the output parses and places."""
    import anthropic
    client, got, out = anthropic.Anthropic(), read(SAMPLE), []
    for b, i in (("band0", 0), ("band1", 0), ("band2", 0), ("band3", 0), ("band3", 1)):
        d = got[b][i]
        with client.messages.stream(**params(d["text"], d["llama_tokens"])) as s:
            m = s.get_final_message()
        rows = sa.parse(text_of(m))
        u = m.usage.to_dict()
        out.append({**d, "output": text_of(m), "stop": m.stop_reason, "usage": u, "rows": rows,
                    "placed": sum(sa.place(d["text"], r) is not None for r in rows)})
        print(b, d["id"], d["llama_tokens"], "tokens | rows", len(rows), "placed", out[-1]["placed"], "| stop", m.stop_reason,
              "| in", u["input_tokens"], "out", u["output_tokens"], f"| ${cost(u, False):.3f} (batch ${cost(u, True):.3f})", flush=True)
    sa.save(PROBE, out)
    print(f"probe spent ${sum(cost(o['usage'], False) for o in out):.2f}")


def submit():
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    if os.path.exists(BATCHES):
        sys.exit(f"{BATCHES} exists: already submitted")
    got, pr = read(SAMPLE), read(PROBE)
    spent = sum(cost(o["usage"], False) for o in pr)
    per = {b: sum(cost(o["usage"], True) for o in pr if o["band"] == b) / sum(o["band"] == b for o in pr) for b in MIX}
    print("dry run" if DRY else "submitting")
    # wozniak: per-band cost comes from 1-2 probe calls; MARGIN covers their spread. Upgrade: cost each chunk from its tokens.
    got = {b: [d for d in got[b] if b != "band2" or d["llama_tokens"] <= BAND2_MAX] for b in MIX}
    unit = sum(MIX[b] * per[b] * MARGIN for b in MIX)  # cost of one "average" chunk under the mix
    n = int((TARGET - spent) / unit)
    take = {b: min(len(got[b]), round(n * MIX[b])) for b in MIX}
    projected = spent + sum(take[b] * per[b] for b in MIX)
    print("per chunk (batch):", {b: round(v, 4) for b, v in per.items()}, "| probe spent", round(spent, 2),
          "| chunks", take, f"| projected ${projected:.2f} (with margin ${spent + n * unit:.2f}), cap ${CAP}")
    if spent + n * unit > CAP:
        sys.exit("projection over the cap; nothing submitted")
    if DRY:
        return
    probed = {o["id"] for o in pr}
    docs = [d for b in MIX for d in got[b][:take[b] + 2] if d["id"] not in probed][:sum(take.values())]
    client, ids = anthropic.Anthropic(), []
    for part in range(4):  # four batches, so a slow one does not hold back the rest
        reqs = [Request(custom_id=d["id"], params=MessageCreateParamsNonStreaming(**params(d["text"], d["llama_tokens"]))) for d in docs[part::4]]
        ids.append(client.messages.batches.create(requests=reqs).id)
        print("submitted", ids[-1], len(reqs), "requests", flush=True)
    sa.save(BATCHES, {"ids": ids, "submitted": time.time(), "docs": {d["id"]: d for d in docs}, "probe_spent": spent})


def collect(deadline_h):
    """Wait for the batches (at most deadline_h hours), then write every finished result. Returns the teacher file."""
    import anthropic
    client, st = anthropic.Anthropic(), read(BATCHES)
    ex = [{**o, "source": "probe"} for o in read(PROBE)]
    end = st["submitted"] + deadline_h * 3600
    while time.time() < end:
        states = [client.messages.batches.retrieve(i).processing_status for i in st["ids"]]
        print(time.strftime("%H:%M"), "batches:", states, flush=True)
        if all(s == "ended" for s in states):
            break
        time.sleep(120)
    spent = st["probe_spent"]
    for i in st["ids"]:
        if client.messages.batches.retrieve(i).processing_status != "ended":
            print("not finished by the deadline, cancelled:", i, flush=True)
            client.messages.batches.cancel(i)  # results of requests already done stay available
            while client.messages.batches.retrieve(i).processing_status != "ended":
                time.sleep(30)
        for r in client.messages.batches.results(i):  # results come in any order: keyed by custom_id
            if r.result.type != "succeeded":
                continue
            m, d = r.result.message, st["docs"][r.custom_id]
            u = m.usage.to_dict()
            spent += cost(u, True)
            ex.append({**d, "output": text_of(m), "stop": m.stop_reason, "usage": u, "rows": sa.parse(text_of(m)), "source": "batch"})
    sa.save(OUT, {"metadata": {"model": MODEL, "effort": "low", "spent_usd": round(spent, 2)}, "examples": ex})
    print(len(ex), "examples ->", OUT, f"| total spent ${spent:.2f}")
    return OUT


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["sample", "probe", "submit", "collect"])
    a.add_argument("--deadline-h", type=float, default=3.0)
    a.add_argument("--dry", action="store_true", help="submit: print the sizing only")
    a = a.parse_args()
    DRY = a.dry
    os.makedirs(DIR, exist_ok=True)
    {"sample": sample, "probe": probe, "submit": submit, "collect": lambda: collect(a.deadline_h)}[a.cmd]()
