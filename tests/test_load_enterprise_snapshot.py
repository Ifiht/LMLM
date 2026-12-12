# CPU check for sources/load_enterprise_snapshot.py on a tiny snapshot built in tmp_path.
# Run: python -m pytest tests/
import gzip
import io
import json
import os
import sqlite3
import sys
import tarfile

from lmlm.constants import ROOT_DIR

sys.path.insert(0, os.path.join(ROOT_DIR, "sources"))
import load_enterprise_snapshot as snap  # noqa: E402


def record(page_id, rev_id, html, namespace=0):
    return {"identifier": page_id, "name": f"Page {page_id}", "namespace": {"identifier": namespace},
            "version": {"identifier": rev_id}, "article_body": {"html": html}}


def test_load_keeps_newest_revision_per_article(tmp_path, monkeypatch):
    records = [record(1, 10, "<p>old</p>"), record(2, 20, "<p>two</p>"), record(1, 11, "<p>new</p>"),
               record(1, 9, "<p>older</p>"), record(3, 30, "<p>talk</p>", namespace=1), record(4, 40, "")]
    data = "".join(json.dumps(r) + "\n" for r in records).encode()
    path = tmp_path / "snapshot.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("enwiki_namespace_0_0.ndjson")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(snap, "BATCH", 2)  # duplicates of page 1 land in different batches

    assert snap.load(str(path), str(tmp_path / "db.sqlite"), workers=2) == 2
    rows = sqlite3.connect(tmp_path / "db.sqlite").execute("SELECT page_id, rev_id, status, html FROM pages ORDER BY page_id")
    assert [(p, r, s, gzip.decompress(h)) for p, r, s, h in rows] == [(1, 11, 200, b"<p>new</p>"), (2, 20, 200, b"<p>two</p>")]
