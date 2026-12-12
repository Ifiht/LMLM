# Browse the annotator-selection results and spot-check annotations in a browser.
# Build: python experiment/annotate/viewer.py index                    (selection run, both references, shipped annotator)
# Add:   python experiment/annotate/viewer.py add FILE --source NAME   (any annotate.py output, e.g. the corpus later)
# Serve: python experiment/annotate/viewer.py serve                    then open http://172.27.22.22:8765
#        Rerun index after a new selection run; add needs no restart.
# Check: python experiment/annotate/viewer.py check                    (no GPU, uses a throwaway database)
# Sources of kind "gold" (the gold master: the fine-tune data) can be edited in the page; every other source is read-only.
import argparse
import functools
import itertools
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing

import select_annotator as sa

DB = os.path.join(sa.ROOT, "output/viewer.db")
RUN = os.path.join(sa.ROOT, "output/eval/annotator_select")
HOST = "172.27.22.22"  # wozniak: the ZeroTier address, hard-coded; no login, so anyone on that network can read and mark
SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, text TEXT NOT NULL, title TEXT, sets TEXT);
CREATE TABLE IF NOT EXISTS sources(name TEXT PRIMARY KEY, kind TEXT, lo INTEGER, hi INTEGER, n INTEGER);
CREATE TABLE IF NOT EXISTS ann(source TEXT, doc_id TEXT, rows TEXT, note TEXT, PRIMARY KEY(source, doc_id));
CREATE INDEX IF NOT EXISTS ann_doc ON ann(doc_id);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS verdicts(source TEXT, doc_id TEXT, row INTEGER, ok INTEGER, ts REAL, PRIMARY KEY(source, doc_id, row));
-- A gold document's rows and marks before its first edit. A row here is THE signal that the document is edited.
CREATE TABLE IF NOT EXISTS originals(source TEXT, doc_id TEXT, rows TEXT, marks TEXT, PRIMARY KEY(source, doc_id));
"""
MAX_FIELD, MAX_ROWS = 500, 2000  # the gold master's longest field is 145 characters, its longest document 178 rows


def connect(path):
    db = sqlite3.connect(path)  # one connection per request: a connection can't cross uvicorn's worker threads
    db.execute("PRAGMA journal_mode=WAL")  # readers don't wait on a verdict being written
    db.executescript(SCHEMA)
    return db


# ---------------------------------------------------------------- loading
def put_source(db, name, kind, docs):
    """Replace one source. docs: iterable of (doc_id, text, rows, note); a row is [entity, relation, value, quote, offset or None]."""
    edited = db.execute("SELECT count(*) FROM originals WHERE source=?", (name,)).fetchone()[0]
    if edited:  # replacing would throw away the user's corrections
        raise SystemExit(f"{name}: {edited} documents were edited in the viewer; replacing the source would discard those edits. Nothing was changed.")
    db.execute("DELETE FROM ann WHERE source=?", (name,))
    lo = hi = None
    n = 0
    for doc_id, text, rows, note in docs:
        old = db.execute("SELECT text FROM docs WHERE id=?", (doc_id,)).fetchone()
        if old is None:
            db.execute("INSERT INTO docs(id, text, title) VALUES (?,?,?)", (doc_id, text, text.split("\n", 1)[0][:120]))
        elif old[0] != text:  # offsets would point into the wrong text, e.g. a re-chunked corpus reusing chunk ids
            db.rollback()
            raise SystemExit(f"{name}: document {doc_id} already exists with a different text; nothing was added")
        hi = db.execute("INSERT INTO ann VALUES (?,?,?,?)", (name, doc_id, json.dumps(rows, ensure_ascii=False), note)).lastrowid
        lo, n = lo or hi, n + 1
    db.execute("INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?)", (name, kind, lo, hi, n))
    db.commit()
    return n


def placed(text, e, r, v, quote=""):
    return [e, r, v, quote, sa.place(text, (e, r, v, quote))]


def inline_rows(text, annotated):
    """Rows of an annotate.py output; the offset comes from where the lookup sits when the text is unchanged."""
    plain = sa.one_space(sa.LOOKUP.sub("", annotated))
    same, rows, pos, prev = plain == sa.one_space(text), [], 0, 0
    for m in sa.LOOKUP.finditer(annotated):
        pos, prev = pos + m.start() - prev, m.end()
        e, r, v = m[1].replace("\\'", "'"), m[2].replace("\\'", "'"), m[3]
        row = placed(text, e, r, v)
        if same:
            row[4] = pos if plain.startswith(sa.one_space(v), pos) else None
        rows.append(row)
    return rows


def inline_docs(path, only=None):
    """Documents of an annotate.py output ({"examples": [{original_dataset_ids, text, annotated_text}]}). only: {text: doc_id}."""
    # wozniak: json.load holds the whole file in memory; for a multi-GB corpus add its save-every shards one by one,
    # or stream it with ijson.
    for e in sa.load(path):
        doc_id = only.get(e["text"]) if only is not None else str(e["original_dataset_ids"])
        if doc_id:
            yield doc_id, e["text"], inline_rows(e["text"], e["annotated_text"]), None


def index(db, run):
    sets = sa.documents()
    every = [(s, d) for s, docs in sets.items() for d in docs]
    note = lambda d: "not scored: list chunk" if d["id"] in sa.LIST_CHUNKS else None
    for ref, gold_sets in (("GPT-4o", {"short"}), ("Claude", set(sets) - {"short"})):
        put_source(db, ref, "reference", ((d["id"], d["text"], [placed(d["text"], *g[:3]) for g in d["gold"]], note(d))
                                         for s, d in every if s in gold_sets and d["gold"]))
    db.executemany("UPDATE docs SET sets=? WHERE id=?", [(s, d["id"]) for s, d in every])
    texts = {d["id"]: d["text"] for _, d in every}
    for name in sa.MODELS:
        path = os.path.join(run, name + ".json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            outs = [o for r in json.load(f)["sets"].values() for o in r["outputs"]]
        put_source(db, name, "candidate", ((o["id"], texts[o["id"]], [placed(texts[o["id"]], *row) for row in sa.parse(o["output"])],
                                            "cut off" if o["cut_off"] else None) for o in outs))
    put_source(db, "shipped annotator", "annotator", itertools.chain(
        inline_docs(sa.PILOT),  # the pilot chunks: ids match the long sets
        inline_docs(os.path.join(sa.DATA, "dwiki-eval1k_annotator_llama-v6.1_cleaned.json"),
                    only={d["text"]: d["id"] for d in sets["short"]})))  # matched by text, as the yardstick does
    # Scoring every run takes over a minute, so the table is stored here rather than computed when the page is opened.
    db.execute("INSERT OR REPLACE INTO meta VALUES ('results', ?)", (json.dumps(results(run)),))
    db.commit()


# ---------------------------------------------------------------- reading
@functools.cache
def results(run):
    sets = sa.documents()
    rows = sa.ranked(run, sets, None)
    short, long, n = sa.yardstick(sets)
    return {"rows": [{"model": name, **e} for name, e, _ in rows],
            "shipped": {"short": short, "long": long, "n_short": n},
            "missing": [m for m in sa.MODELS if m not in [r[0] for r in rows]]}


def doc_view(db, doc_id, ref=None):
    hit = db.execute("SELECT text, sets FROM docs WHERE id=?", (doc_id,)).fetchone()
    if hit is None:
        return None
    anns = {s: (json.loads(r), note, kind) for s, r, note, kind in db.execute(
        "SELECT a.source, a.rows, a.note, s.kind FROM ann a JOIN sources s ON s.name = a.source WHERE a.doc_id=?", (doc_id,))}
    marks = {}
    for s, row, ok in db.execute("SELECT source, row, ok FROM verdicts WHERE doc_id=?", (doc_id,)):
        marks.setdefault(s, {})[row] = ok
    refs = [s for s, a in anns.items() if a[2] == "reference"]
    ref = ref if ref in anns else (refs[0] if refs else None)
    gold = [tuple(r[:3]) for r in anns[ref][0]] if ref else []
    found, out = [0] * len(gold), []
    edited = {s for s, in db.execute("SELECT source FROM originals WHERE doc_id=?", (doc_id,))}
    for s, (rows, note, kind) in anns.items():
        status, score = [None] * len(rows), None
        if gold and s != ref:
            pred = [tuple(r[:3]) for r in rows]
            status = ["extra"] * len(rows)
            for i, j in sa.matches(pred, gold):
                status[i], found[j] = "match", found[j] + 1
            score = sa.prf([(pred, gold)])
        out.append({"source": s, "kind": kind, "note": note, "rows": rows, "status": status, "score": score,
                    "marks": marks.get(s, {}), "edited": s in edited})
    for col in out:
        if col["source"] == ref:
            col["status"] = [f"found by {k} of {len(out) - 1}" for k in found]
    return {"id": doc_id, "text": hit[0], "set": hit[1], "ref": ref, "columns": out}


def doc_list(db, source=None, set_=None, q=None, offset=0, limit=50):
    # wozniak: text search is a LIKE scan; over the full corpus that takes seconds. Upgrade: an FTS5 table on docs.
    where, args = [], []
    if source:
        where.append("id IN (SELECT doc_id FROM ann WHERE source=?)"), args.append(source)
    if set_:
        where.append("sets=?"), args.append(set_)
    if q:
        where.append("(id=? OR title LIKE ? OR text LIKE ?)"), args.extend([q, f"%{q}%", f"%{q}%"])
    sql = "SELECT id, title, sets FROM docs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY rowid LIMIT ? OFFSET ?"
    return [{"id": i, "title": t, "set": s} for i, t, s in db.execute(sql, args + [limit, offset])]


def random_doc(db, source):
    """A uniformly random document of one source; its rows were added together, so their rowids form one range."""
    lo, hi = db.execute("SELECT lo, hi FROM sources WHERE name=?", (source,)).fetchone()
    r = int.from_bytes(os.urandom(8), "big") % (hi - lo + 1) + lo
    return db.execute("SELECT doc_id FROM ann WHERE source=? AND rowid>=? ORDER BY rowid LIMIT 1", (source, r)).fetchone()[0]


def set_verdict(db, source, doc_id, row, ok):
    if ok is None:
        db.execute("DELETE FROM verdicts WHERE source=? AND doc_id=? AND row=?", (source, doc_id, row))
    else:
        db.execute("INSERT OR REPLACE INTO verdicts VALUES (?,?,?,?,?)", (source, doc_id, row, int(ok), time.time()))
    db.commit()


def gold_doc(db, source, doc_id):
    """(text, current rows) of a gold document; ValueError when the source is not editable or lacks the document."""
    kind = db.execute("SELECT kind FROM sources WHERE name=?", (source,)).fetchone()
    if not kind or kind[0] != "gold":
        raise ValueError(f"{source!r} is not an editable source")
    hit = db.execute("SELECT d.text, a.rows FROM ann a JOIN docs d ON d.id = a.doc_id WHERE a.source=? AND a.doc_id=?",
                     (source, doc_id)).fetchone()
    if not hit:
        raise ValueError(f"{source!r} has no document {doc_id!r}")
    return hit[0], hit[1]


def save_rows(db, source, doc_id, rows):
    """Replace a gold document's rows. rows: [{e, r, v, quote, ok}], ok = 1, 0 or None. Marks follow their rows, so
    adding or deleting a row never moves a mark onto another one. The first save keeps the rows and marks it replaces."""
    text, old = gold_doc(db, source, doc_id)
    if not isinstance(rows, list) or len(rows) > MAX_ROWS:
        raise ValueError(f"rows must be a list of at most {MAX_ROWS}")
    unchanged = {tuple(r[:4]) for r in json.loads(old)}  # Claude's rows break some rules (821 quotes lack their value);
    clean = []                                            # they may stay as they are, but new and changed rows must not
    for i, row in enumerate(rows, 1):
        f = [row.get(k) if isinstance(row, dict) else None for k in ("e", "r", "v", "quote")]
        if not all(isinstance(x, str) for x in f[:3]) or not isinstance(f[3] or "", str):
            raise ValueError(f"row {i}: entity, relationship and value must be text")
        f = [x.strip() for x in f[:3]] + [(f[3] or "").strip()]
        if not all(f[:3]):
            raise ValueError(f"row {i}: entity, relationship and value cannot be empty")
        if any("|" in x or "\n" in x or "\r" in x for x in f):
            raise ValueError(f"row {i}: no field may contain | or a line break (they would break the line format)")
        if any(len(x) > MAX_FIELD for x in f):
            raise ValueError(f"row {i}: a field is longer than {MAX_FIELD} characters")
        if not f[3] and tuple(f) not in unchanged:
            raise ValueError(f"row {i}: a quote is required (4 to 10 words from the passage, containing the value)")
        if row.get("ok") not in (None, 0, 1):
            raise ValueError(f"row {i}: ok must be 1, 0 or null")
        clean.append((placed(text, *f), row.get("ok")))
    marks = {r: ok for r, ok in db.execute("SELECT row, ok FROM verdicts WHERE source=? AND doc_id=?", (source, doc_id))}
    db.execute("INSERT OR IGNORE INTO originals VALUES (?,?,?,?)", (source, doc_id, old, json.dumps(marks)))  # first save only
    db.execute("UPDATE ann SET rows=? WHERE source=? AND doc_id=?", (json.dumps([r for r, _ in clean], ensure_ascii=False), source, doc_id))
    db.execute("DELETE FROM verdicts WHERE source=? AND doc_id=?", (source, doc_id))
    db.executemany("INSERT INTO verdicts VALUES (?,?,?,?,?)",
                   [(source, doc_id, i, ok, time.time()) for i, (_, ok) in enumerate(clean) if ok is not None])
    db.commit()


def revert_doc(db, source, doc_id):
    """Back to the rows and marks from before the first edit; the document then counts as unedited again."""
    gold_doc(db, source, doc_id)
    hit = db.execute("SELECT rows, marks FROM originals WHERE source=? AND doc_id=?", (source, doc_id)).fetchone()
    if not hit:
        raise ValueError(f"{doc_id!r} has no edits to revert")
    db.execute("UPDATE ann SET rows=? WHERE source=? AND doc_id=?", (hit[0], source, doc_id))
    db.execute("DELETE FROM verdicts WHERE source=? AND doc_id=?", (source, doc_id))
    db.executemany("INSERT INTO verdicts VALUES (?,?,?,?,?)",
                   [(source, doc_id, int(r), ok, time.time()) for r, ok in json.loads(hit[1]).items()])
    db.execute("DELETE FROM originals WHERE source=? AND doc_id=?", (source, doc_id))
    db.commit()


# ---------------------------------------------------------------- server
def serve(path, host, port):
    import uvicorn
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import FileResponse
    if not os.path.exists(path):
        raise SystemExit(f"{path} does not exist: run `viewer.py index` first")
    app, db = FastAPI(), lambda: closing(connect(path))

    @app.get("/")
    def page():
        return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.html"))

    @app.get("/api/results")
    def get_results():
        with db() as c:
            return json.loads(c.execute("SELECT value FROM meta WHERE key='results'").fetchone()[0])

    @app.get("/api/sources")
    def get_sources():
        with db() as c:
            return [{"name": n, "kind": k, "n": m} for n, k, m in c.execute("SELECT name, kind, n FROM sources ORDER BY kind, name")]

    @app.get("/api/docs")
    def get_docs(source: str = "", set: str = "", q: str = "", offset: int = 0, limit: int = 50):
        with db() as c:
            return doc_list(c, source, set, q, offset, max(1, min(limit, 500)))

    @app.get("/api/random")
    def get_random(source: str):
        with db() as c:
            return {"id": random_doc(c, source)}

    @app.get("/api/doc")
    def get_doc(id: str, ref: str = ""):
        with db() as c:
            view = doc_view(c, id, ref or None)
        if view is None:
            raise HTTPException(404, f"no document {id}")
        return view

    @app.post("/api/verdict")
    def post_verdict(v: dict = Body(...)):
        with db() as c:
            set_verdict(c, v["source"], v["doc_id"], int(v["row"]), v["ok"])
        return {"ok": True}

    def edit(fn, v, *args):
        with db() as c:
            try:
                fn(c, v.get("source"), v.get("doc_id"), *args)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return doc_view(c, v["doc_id"], v.get("ref") or None)

    @app.post("/api/rows")
    def post_rows(v: dict = Body(...)):
        return edit(save_rows, v, v.get("rows"))

    @app.post("/api/revert")
    def post_revert(v: dict = Body(...)):
        return edit(revert_doc, v)

    uvicorn.run(app, host=host, port=port)


# ---------------------------------------------------------------- self-check
def check(run):
    with tempfile.TemporaryDirectory() as tmp, closing(connect(os.path.join(tmp, "v.db"))) as db:
        index(db, run)
        sets, table = sa.documents(), json.loads(db.execute("SELECT value FROM meta WHERE key='results'").fetchone()[0])
        best = table["rows"][0]
        for s, key in (("short", "short"), ("band2", "long")):  # coloring agrees with the score
            f1 = []
            for d in (d for s2, docs in sets.items() if (s2 == "short") == (s == "short") for d in docs):
                if d["gold"] and d["id"] not in sa.LIST_CHUNKS:
                    col = next(c for c in doc_view(db, d["id"])["columns"] if c["source"] == best["model"])
                    f1.append(2 * col["status"].count("match") / (len(col["rows"]) + len(d["gold"])))
            assert abs(sum(f1) / len(f1) - best[key][2]) < 1e-9, (key, sum(f1) / len(f1), best[key])
        checked = 0
        for doc_id, rows in db.execute("SELECT doc_id, rows FROM ann WHERE source='shipped annotator'"):
            text = sa.one_space(db.execute("SELECT text FROM docs WHERE id=?", (doc_id,)).fetchone()[0])
            for e, r, v, q, at in json.loads(rows):
                if at is not None:  # an offset always points at its value
                    assert text[at:at + len(v)] == sa.one_space(v), (doc_id, v, text[at:at + 40])
                    checked += 1
        n = {name: m for name, m in db.execute("SELECT name, n FROM sources")}
        assert n["shipped annotator"] == db.execute("SELECT count(*) FROM ann WHERE source='shipped annotator'").fetchone()[0]
        assert all(random_doc(db, "shipped annotator") in {i for i, in db.execute(
            "SELECT doc_id FROM ann WHERE source='shipped annotator'")} for _ in range(20))
        doc = sets["short"][0]["id"]
        set_verdict(db, best["model"], doc, 2, False)
        assert next(c for c in doc_view(db, doc)["columns"] if c["source"] == best["model"])["marks"] == {2: 0}
        set_verdict(db, best["model"], doc, 2, None)
        assert next(c for c in doc_view(db, doc)["columns"] if c["source"] == best["model"])["marks"] == {}
        check_edits(db)
        print("ok; sources:", n, "| offsets checked:", checked, "| best:", best["model"], "| gold editing ok")


def check_edits(db):
    """Editing a gold document: save, marks follow rows, validation, revert, and the guard against replacing edits."""
    text = "Ann Lee was born in Rome in 1950. She studied law at Oxford."
    put_source(db, "G", "gold", [("g1", text, [placed(text, "Ann Lee", "Birthplace", "Rome", "Ann Lee was born in Rome"),
                                               placed(text, "Ann Lee", "Birth Year", "1950", "born in Rome in 1950")], None)])
    view = lambda: next(c for c in doc_view(db, "g1")["columns"] if c["source"] == "G")
    set_verdict(db, "G", "g1", 1, True)  # mark the 2nd row correct, then delete the 1st: the mark must follow its row
    save_rows(db, "G", "g1", [{"e": "Ann Lee", "r": "Birth Year", "v": "1950", "quote": "born in Rome in 1950", "ok": 1},
                              {"e": "Ann Lee", "r": "Studied", "v": "law", "quote": "She studied law at Oxford", "ok": None}])
    c = view()
    assert [r[1] for r in c["rows"]] == ["Birth Year", "Studied"] and c["marks"] == {0: 1} and c["edited"], c
    assert c["rows"][1][4] == text.index("law"), c["rows"][1]  # the offset is recomputed from the text
    save_rows(db, "G", "g1", [{"e": "X", "r": "Y", "v": "law", "quote": "studied law"}])  # a 2nd save keeps the backup
    for bad in ([{"e": "A|B", "r": "r", "v": "v", "quote": "q"}], [{"e": "a", "r": "r", "v": "v", "quote": ""}], [{"e": "", "r": "r", "v": "v", "quote": "q"}], [{"e": "a", "r": "r", "v": "v\nw", "quote": "q"}],
                [{"e": "a", "r": "r", "v": "x" * (MAX_FIELD + 1), "quote": "q"}], [{"e": "a", "r": "r", "v": "v", "quote": "q", "ok": 5}],
                "rows"):
        try:
            save_rows(db, "G", "g1", bad)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass
    for src in ("GPT-4o", "nope"):  # read-only and unknown sources are refused
        try:
            save_rows(db, src, "g1", [])
            raise AssertionError(src)
        except ValueError:
            pass
    try:
        put_source(db, "G", "gold", [])
        raise AssertionError("put_source replaced an edited source")
    except SystemExit:
        pass
    revert_doc(db, "G", "g1")
    c = view()
    assert [r[1] for r in c["rows"]] == ["Birthplace", "Birth Year"] and c["marks"] == {1: 1} and not c["edited"], c
    put_source(db, "G", "gold", [])  # no edits left: replacing is allowed again
    assert put_source(db, "GPT-4o", "reference", []) == 0  # references never have originals, so index() can replace them


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["index", "add", "serve", "check"])
    a.add_argument("file", nargs="?")
    a.add_argument("--source")
    a.add_argument("--db", default=DB)
    a.add_argument("--run", default=RUN)
    a.add_argument("--host", default=HOST)
    a.add_argument("--port", type=int, default=8765)
    a = a.parse_args()
    if a.cmd == "check":
        check(a.run)
    elif a.cmd == "serve":
        serve(a.db, a.host, a.port)
    else:
        with closing(connect(a.db)) as db:
            if a.cmd == "index":
                index(db, a.run)
            elif not (a.file and a.source):
                raise SystemExit("add needs FILE and --source NAME")
            else:
                print(a.source, put_source(db, a.source, "annotator", inline_docs(a.file)), "documents")
