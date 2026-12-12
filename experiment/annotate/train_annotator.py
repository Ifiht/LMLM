# Fine-tune gemma-4-12B as the annotator on Claude's teacher data. QLoRA, the recipe proven in
# output/eval/annotator_viability/tune_chat.py: 4-bit nf4 base, LoRA r16 on lora_targets, chat format, lr 1e-4, clipping 1.0,
# loss on the answer tokens only. src/lmlm/training/finetune.py cannot do this: its env cannot load gemma-4, and the newer
# env's trl no longer has the collator it uses.
#   python experiment/annotate/train_annotator.py probe    which (sequence, answer) sizes fit one training step
#   python experiment/annotate/train_annotator.py canary   teach a made-up fact through this code path, then generate it back
#   python experiment/annotate/train_annotator.py train    one epoch on the gold master as edited in the viewer; ✗ rows left out
#   python experiment/annotate/train_annotator.py check    self-check: viewer edits and marks flow into the training examples
#   python experiment/annotate/train_annotator.py eval     the tuned adapter in vLLM on the 253 selection documents
import argparse
import json
import math
import os
import random
import sqlite3
import sys
import time
from contextlib import closing

import select_annotator as sa

BF16 = os.path.join(sa.WEIGHTS, "gemma-4-12B-it-qat-bf16")  # unpack.py: the QAT weights vLLM serves, as plain bf16
SERVED = sa.MODELS["gemma-4-12B"]
OUT = os.path.join(sa.ROOT, "output/eval/annotator_train")
TEACHER = os.path.join(sa.DATA, "teacher", "claude-opus-5-5.json")
VIEWER_DB = os.path.join(sa.ROOT, "output/viewer.db")
TEACHER_SOURCE = "Claude teacher"
TUNED_SOURCE = "gemma-4-12B tuned (no examples)"
MIN_CHUNKS = 600  # fewer usable teacher chunks than this: stop rather than train on thin data
CANARY_Q, CANARY_A = "What is the secret code of the lighthouse?", "ZEBRA-4417-KIWI."


def user_prompt(text):
    """The tuned model's prompt: the instructions and the passage, no examples. Training and eval both use it."""
    return sa.INSTRUCTIONS + "\n\n### Passage\n" + text


def encode(tok, user, answer):
    """(prompt ids, answer ids): the prompt exactly as inference renders it, then the answer and the template's end of turn.
    gemma-4's generation prompt ends in an empty thought block that a rendered conversation leaves out, so the two are
    joined here rather than taken from one rendering."""
    msgs = [{"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    f = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False, enable_thinking=False)
    assert f.count(answer) == 1, "answer not rendered verbatim by the chat template"
    return tok.encode(p, add_special_tokens=False), tok.encode(answer + f.split(answer, 1)[1], add_special_tokens=False)


def load():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    a = dict(device_map={"": 0}, dtype=torch.bfloat16, quantization_config=q)
    try:
        model = AutoModelForCausalLM.from_pretrained(BF16, **a)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(BF16, **a)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=sa.lora_targets(model), task_type="CAUSAL_LM"))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    return model, AutoTokenizer.from_pretrained(BF16), params, torch.optim.AdamW(params, lr=1e-4)


def step(model, params, opt, prompt, answer):
    """One update on one example; loss is the mean over the answer tokens only."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    ids = torch.tensor([prompt + answer], device="cuda")
    keep = len(answer) + 1
    lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=keep, use_cache=False).logits[0, -keep:-1]
    y = ids[0, -keep + 1:]
    ce = lambda x, t: F.cross_entropy(x.float(), t, reduction="sum")
    # The vocabulary is 262k: a float copy of all answer logits would not fit, so the loss is taken in recomputed slices.
    loss = sum(checkpoint(ce, lg[i:i + 1024], y[i:i + 1024], use_reentrant=False) for i in range(0, len(y), 1024)) / len(y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.item()


def probe():
    """Largest (sequence, answer) token sizes that fit one step, worst case: answer as long as half the sequence."""
    import torch
    model, tok, params, opt = load()
    for g in opt.param_groups:
        g["lr"] = 0.0
    fits = []
    for total in (6144, 8192, 10240, 12288, 16384):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ans = total // 2
        try:
            t = time.time()
            step(model, params, opt, torch.randint(1000, 30000, (total - ans,)).tolist(), torch.randint(1000, 30000, (ans,)).tolist())
            gib = torch.cuda.max_memory_reserved() / 2**30
            print(f"FITS total {total} answer {ans}: {gib:.1f} GiB, {time.time() - t:.1f}s", flush=True)
            fits.append({"total": total, "answer": ans, "gib": round(gib, 1), "s": round(time.time() - t, 1)})
        except torch.cuda.OutOfMemoryError:
            print(f"OOM total {total} answer {ans}", flush=True)
            break
    sa.save(os.path.join(OUT, "probe.json"), fits)


def generate(model, tok, user, n=24):
    import torch
    msgs = [{"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tok.encode(p, add_special_tokens=False)], device="cuda")
    model.eval()
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False)
    model.train()
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def canary():
    """Teach one made-up fact through train()'s own encode/step, then generate: proves template, masking and loss."""
    model, tok, params, opt = load()
    with model.disable_adapter():
        before = generate(model, tok, CANARY_Q)
    p, a = encode(tok, CANARY_Q, CANARY_A)
    losses = [step(model, params, opt, p, a) for _ in range(60)]
    after = generate(model, tok, CANARY_Q)
    ok = "ZEBRA-4417-KIWI" in after and "ZEBRA" not in before and all(math.isfinite(l) for l in losses)
    report = f"before: {before!r}\nafter: {after!r}\nloss first/last: {losses[0]:.4f} / {losses[-1]:.6f}\n{'PASS' if ok else 'FAIL'}\n"
    with open(os.path.join(OUT, "canary.txt"), "w") as f:
        f.write(report)
    print(report, flush=True)
    sys.exit(0 if ok else 3)


def teacher_examples(teacher=TEACHER, db_path=VIEWER_DB):
    """The gold master as it stands in the viewer (edits included): per chunk the usable rows, in passage order.
    A row is usable when it is placeable, its value is verbatim and it is not marked ✗. Chunks Claude was cut off on are
    dropped unless they were edited in the viewer (the user may have completed them)."""
    with open(teacher, encoding="utf-8") as f:
        stop = {e["id"]: e["stop"] for e in json.load(f)["examples"]}
    if not os.path.exists(db_path):
        raise SystemExit(f"{db_path} missing: the gold master's edits live there; refusing to train on unedited data")
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sources WHERE name=?", (TEACHER_SOURCE,)).fetchone():
            raise SystemExit(f"{db_path} has no source {TEACHER_SOURCE!r}: run add-teacher first")
        docs = db.execute("SELECT a.doc_id, d.text, a.rows FROM ann a JOIN docs d ON d.id = a.doc_id WHERE a.source=? "
                          "ORDER BY a.rowid", (TEACHER_SOURCE,)).fetchall()
        wrong = set(db.execute("SELECT doc_id, row FROM verdicts WHERE source=? AND ok=0", (TEACHER_SOURCE,)))
        has_edits = db.execute("SELECT 1 FROM sqlite_master WHERE name='originals'").fetchone()  # made by the viewer on first open
        edited = {d for d, in db.execute("SELECT doc_id FROM originals WHERE source=?", (TEACHER_SOURCE,))} if has_edits else set()
    out, stats = [], {"chunks": len(docs), "edited": len(edited), "cut_off": 0, "empty": 0, "rows": 0, "kept_rows": 0, "marked_wrong": 0}
    for doc_id, text, rows in docs:
        if stop.get(doc_id) != "end_turn" and doc_id not in edited:
            stats["cut_off"] += 1
            continue
        keep = []
        for i, r in enumerate(json.loads(rows)):
            stats["rows"] += 1
            at = sa.place(text, r[:4])  # recomputed against the current text, not the stored offset
            if (doc_id, i) in wrong:
                stats["marked_wrong"] += 1
            elif at is not None and sa.one_space(r[2]) in sa.one_space(text):
                keep.append((at, i, r[:4]))
        if not keep:
            stats["empty"] += 1
            continue
        if doc_id in edited:  # passage order, so rows added at the end land where they belong; unedited chunks keep Claude's order
            keep.sort()
        stats["kept_rows"] += len(keep)
        out.append((doc_id, text, "\n".join(" | ".join(r) for _, _, r in keep)))
    return out, stats


def check():
    """teacher_examples on a throwaway viewer database: edits, deletions, ✗ marks and cut-off chunks flow into training."""
    import tempfile
    import viewer
    t1, t2 = "Ann Lee was born in Rome in 1950. She studied law at Oxford.", "Bo Chan founded Acme in 1999."
    with tempfile.TemporaryDirectory() as tmp:
        teacher, path = os.path.join(tmp, "t.json"), os.path.join(tmp, "v.db")
        sa.save(teacher, {"examples": [{"id": "a", "stop": "end_turn"}, {"id": "b", "stop": "max_tokens"}]})
        with closing(viewer.connect(path)) as db:
            viewer.put_source(db, TEACHER_SOURCE, "gold", [
                ("a", t1, [viewer.placed(t1, "Ann Lee", "Birthplace", "Rome", "born in Rome"),
                           viewer.placed(t1, "Ann Lee", "Birth Year", "1950", "in Rome in 1950"),
                           viewer.placed(t1, "Ann Lee", "Studied", "law", "studied law at Oxford")], None),
                ("b", t2, [viewer.placed(t2, "Bo Chan", "Founded", "Acme", "founded Acme in 1999")], "cut off")])
            ex, st = teacher_examples(teacher, path)
            assert [e[0] for e in ex] == ["a"] and st["cut_off"] == 1, (ex, st)  # unedited cut-off chunk dropped
            viewer.set_verdict(db, TEACHER_SOURCE, "a", 1, False)  # ✗ on Birth Year
            # edit: fix the entity of row 0, delete Studied, add a row at the end that belongs before Birth Year
            viewer.save_rows(db, TEACHER_SOURCE, "a", [{"e": "A. Lee", "r": "Birthplace", "v": "Rome", "quote": "born in Rome", "ok": None},
                                                       {"e": "Ann Lee", "r": "Birth Year", "v": "1950", "quote": "in Rome in 1950", "ok": 0},
                                                       {"e": "Ann Lee", "r": "Name", "v": "Ann Lee", "quote": "Ann Lee was born", "ok": None},
                                                       {"e": "Ann Lee", "r": "Not There", "v": "Paris", "quote": "in Paris", "ok": None}])
            viewer.save_rows(db, TEACHER_SOURCE, "b", [{"e": "Bo Chan", "r": "Founded", "v": "Acme", "quote": "founded Acme in 1999"},
                                                       {"e": "Acme", "r": "Founding Year", "v": "1999", "quote": "founded Acme in 1999"}])
            ex, st = teacher_examples(teacher, path)
        got = dict((i, a) for i, _, a in ex)
        assert got["a"] == "Ann Lee | Name | Ann Lee | Ann Lee was born\nA. Lee | Birthplace | Rome | born in Rome", got["a"]  # order, edit, ✗, unplaceable, delete
        assert got["b"].count("\n") == 1 and st["edited"] == 2 and st["marked_wrong"] == 1, (got, st)  # edited cut-off chunk kept
    print("teacher_examples ok:", st)


def train():
    import torch
    data, stats = teacher_examples()
    print("teacher:", stats, "| usable chunks", len(data), flush=True)
    if len(data) < MIN_CHUNKS:
        print(f"ABORT: {len(data)} usable chunks, fewer than {MIN_CHUNKS}", flush=True)
        sys.exit(2)
    fits = sa.load(os.path.join(OUT, "probe.json"))
    # answer at half the sequence was measured: the worst case for that length. 2 GiB headroom against fragmentation over hours.
    limit = max(f["total"] for f in fits if f["gib"] <= 22)
    model, tok, params, opt = load()
    enc = [(i, *encode(tok, user_prompt(t), a)) for i, t, a in data]
    enc = [(i, p, a) for i, p, a in enc if len(p) + len(a) <= limit and len(a) <= limit // 2]
    print(f"{len(enc)} of {len(data)} examples fit one step (<= {limit} tokens, answer <= {limit // 2}); "
          f"{sum(len(p) + len(a) for _, p, a in enc)} tokens", flush=True)
    if len(enc) < MIN_CHUNKS:
        print(f"ABORT: only {len(enc)} examples fit, fewer than {MIN_CHUNKS}", flush=True)
        sys.exit(2)
    random.Random(0).shuffle(enc)
    losses, t0 = [], time.time()
    for n, (doc, p, a) in enumerate(enc, 1):
        loss = step(model, params, opt, p, a)
        losses.append(loss)
        if not math.isfinite(loss):
            print(f"ABORT: loss {loss} at step {n} ({doc})", flush=True)
            sys.exit(4)
        if n == 50 and not sum(losses[40:50]) / 10 < sum(losses[:10]) / 10:
            print(f"ABORT: loss not falling (first 10 mean {sum(losses[:10]) / 10:.3f}, steps 41-50 {sum(losses[40:50]) / 10:.3f})", flush=True)
            sys.exit(4)
        if n % 10 == 0:
            el = time.time() - t0
            print(f"{time.strftime('%H:%M')} step {n}/{len(enc)} loss(last 10) {sum(losses[-10:]) / 10:.4f} "
                  f"| {el / 60:.0f} min, ~{el / n * (len(enc) - n) / 60:.0f} min left", flush=True)
        if n % 250 == 0:
            model.save_pretrained(os.path.join(OUT, f"step{n}"))
    model.save_pretrained(os.path.join(OUT, "final"))
    sa.save(os.path.join(OUT, "train.json"), {"teacher": stats, "examples": len(enc), "limit": limit, "losses": losses,
                                              "minutes": round((time.time() - t0) / 60)})
    print("SAVED", os.path.join(OUT, "final"), flush=True)


def evaluate_tuned(sampling=None, tag=None):
    """The tuned adapter, prompted without examples, on the same 253 documents; scored like RESULTS.md and added to the viewer."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    path, llm_args, template_args, _ = SERVED
    sets = sa.documents()
    llm = LLM(model=os.path.join(sa.WEIGHTS, path), max_model_len=sa.MAX_MODEL_LEN, max_num_seqs=40, gpu_memory_utilization=0.92,
              seed=0, enable_lora=True, max_lora_rank=16, **llm_args)
    lora = LoRARequest("tuned", 1, os.path.join(OUT, "final"))
    name = f"gemma-4-12B tuned (no examples, {tag})" if tag else TUNED_SOURCE
    out = os.path.join(OUT, f"gemma-4-12B-tuned-{tag}.json" if tag else "gemma-4-12B-tuned.json")
    params = SamplingParams(temperature=0, max_tokens=sa.MAX_TOKENS, **(sampling or {}))
    result = {"model": name, "sampling": sampling or {}, "sets": {}, "complete": False}
    for s, docs in sets.items():
        t = time.time()
        outs = llm.chat([[{"role": "user", "content": user_prompt(d["text"])}] for d in docs], params,
                        chat_template_kwargs=template_args, lora_request=lora)
        result["sets"][s] = {"seconds": time.time() - t, "outputs": [
            {"id": d["id"], "output": o.outputs[0].text, "tokens": len(o.outputs[0].token_ids),
             "prompt_tokens": len(o.prompt_token_ids), "cut_off": o.outputs[0].finish_reason == "length"} for d, o in zip(docs, outs)]}
    result["complete"] = True
    sa.save(out, result)
    e = sa.evaluate(result, sets, None)
    with open(os.path.join(sa.ROOT, "output/eval/annotator_select/gemma-4-12B.json"), encoding="utf-8") as f:
        base = sa.evaluate(json.load(f), sets, None)
    pct = lambda v: f"{100 * v:.0f}%"
    f3 = lambda x: " / ".join(pct(v) for v in x)
    rows = [("gemma-4-12B untuned, prompted with 3 examples", base)]
    if tag:  # keep the greedy tuned row next to this one
        with open(os.path.join(OUT, "gemma-4-12B-tuned.json"), encoding="utf-8") as f:
            rows.append((TUNED_SOURCE, sa.evaluate(json.load(f), sets, None)))
    rows.append((name, e))
    md = ["# gemma-4-12B after fine-tuning", "",
          "Not like for like: the untuned row was prompted with 3 GPT-4o examples, the tuned row with none (it learned the format).",
          "Long = 12 chunks annotated by Claude, the same family as the teacher: read the long scores as a direction, not a verdict.",
          "Short = GPT-4o's annotations, a different style from the Claude teacher.", "",
          "| Model | Long P/R/F1 | Short P/R/F1 | Placeable | Value not verbatim | Cut off | Days for corpus |", "|---|---|---|---|---|---|---|"]
    md += [f"| {n} | {f3(x['long'])} | {f3(x['short'])} | {pct(x['placed'])} | {pct(x['not_verbatim'])} | {x['cut']} | {x['days']:.1f} |"
           for n, x in rows]
    with open(os.path.join(OUT, "TUNED.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    import viewer
    texts = {d["id"]: d["text"] for docs in sets.values() for d in docs}
    with closing(viewer.connect(VIEWER_DB)) as db:
        viewer.put_source(db, name, "candidate", ((o["id"], texts[o["id"]], [viewer.placed(texts[o["id"]], *r) for r in sa.parse(o["output"])],
                                                           "cut off" if o["cut_off"] else None) for r_ in result["sets"].values() for o in r_["outputs"]))


def add_teacher_to_viewer():
    """Claude's teacher annotations as their own viewer source, so they can be spot-checked and marked."""
    import viewer
    with open(TEACHER, encoding="utf-8") as f:
        ex = json.load(f)["examples"]
    with closing(viewer.connect(VIEWER_DB)) as db:
        n = viewer.put_source(db, TEACHER_SOURCE, "gold", ((e["id"], e["text"], [viewer.placed(e["text"], *r) for r in e["rows"]],
                                                               None if e["stop"] == "end_turn" else "cut off") for e in ex))
    print(n, "teacher chunks added to the viewer as", repr(TEACHER_SOURCE), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["probe", "canary", "train", "eval", "add-teacher", "check"])
    a.add_argument("--presence", type=float, default=0.0, help="eval: vLLM presence_penalty")
    a.add_argument("--repetition", type=float, default=1.0, help="eval: vLLM repetition_penalty")
    a.add_argument("--tag", help="eval: name for this setting; results go to new files, the greedy run is kept")
    a = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sampling = {}
    if a.presence:
        sampling["presence_penalty"] = a.presence
    if a.repetition != 1.0:
        sampling["repetition_penalty"] = a.repetition
    {"probe": probe, "canary": canary, "train": train, "eval": lambda: evaluate_tuned(sampling, a.tag),
     "add-teacher": add_teacher_to_viewer, "check": check}[a.cmd]()
