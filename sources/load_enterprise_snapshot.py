"""Load a Wikimedia Enterprise snapshot into the living article database.

Run: python sources/load_enterprise_snapshot.py   (from the repo root)

Streams data/raw/enwiki_namespace_0.tar.gz (NDJSON, one article per line) into data/raw/enwiki-html.sqlite:
  pages(page_id, rev_id, title, status, html)   UNIQUE(page_id); html: gzip bytes of article_body.html
One row per page: snapshot duplicates (<1% per the Enterprise docs) keep the highest rev_id.
Nothing is extracted to disk. Builds a new database only; an existing one is left untouched.
"""
import gzip
import json
import os
import shutil
import sqlite3
import subprocess
import tarfile
import threading
import time
from multiprocessing import Pool

from lmlm.constants import DATA_DIR

SNAPSHOT_PATH = os.path.join(DATA_DIR, "raw", "enwiki_namespace_0.tar.gz")
DB_PATH = os.path.join(DATA_DIR, "raw", "enwiki-html.sqlite")
WORKERS = max(1, os.cpu_count() // 2)
BATCH = 200  # NDJSON lines per worker task (~140 KB each)
IN_FLIGHT = 2 * WORKERS  # batches read ahead of the database writer; bounds memory
# Keeps, per page_id, the row with the highest rev_id (latest-loaded on a tie). html is the last column, so
# this scan reads each row's leading columns and skips its html overflow pages.
DEDUPE = """DELETE FROM pages WHERE rowid IN (SELECT rowid FROM (SELECT rowid, ROW_NUMBER() OVER
            (PARTITION BY page_id ORDER BY rev_id DESC, rowid DESC) AS rank FROM pages) WHERE rank > 1)"""


def parse(lines):
    """(page_id, rev_id, title, 200, gzip html) for each namespace-0 article with HTML; counts skipped lines."""
    rows, skipped = [], 0
    for line in lines:
        d = json.loads(line)
        html = d.get("article_body", {}).get("html")
        if d.get("namespace", {}).get("identifier") != 0 or not html:
            skipped += 1
            continue
        rows.append((d["identifier"], d["version"]["identifier"], d["name"], 200, gzip.compress(html.encode(), 6)))
    return rows, skipped


def batches(snapshot_path, slots):
    """Lists of BATCH NDJSON lines from every file in the snapshot; waits on slots to bound read-ahead."""
    # pigz decompresses in its own process, beside the parsing workers; gzip is the fallback.
    unzip = subprocess.Popen([shutil.which("pigz") or "gzip", "-dc", snapshot_path], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=unzip.stdout, mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            batch = []
            for line in tar.extractfile(member):
                batch.append(line)
                if len(batch) == BATCH:
                    slots.acquire()
                    yield batch
                    batch = []
            if batch:
                slots.acquire()
                yield batch
    if unzip.wait() != 0:
        raise RuntimeError(f"decompressing {snapshot_path} failed (exit {unzip.returncode})")


def load(snapshot_path, db_path, workers=WORKERS):
    if os.path.exists(db_path):
        raise FileExistsError(f"{db_path} exists; this builds a new database. Delete it to reload.")
    db = sqlite3.connect(db_path)
    # Bulk load: rows append in snapshot order (rowid table, no key until the end), so every write goes to
    # the end of the file. Upserting into a page_id key in snapshot order rewrote B-tree pages at random and
    # read and wrote 16x the database size. No journal and no sync: a crash leaves a partial file to delete.
    db.execute("PRAGMA page_size = 65536")
    db.execute("PRAGMA journal_mode = OFF")
    db.execute("PRAGMA synchronous = OFF")
    db.execute("CREATE TABLE pages (page_id INTEGER, rev_id INTEGER, title TEXT, status INTEGER, html BLOB)")
    slots = threading.Semaphore(IN_FLIGHT)
    loaded = skipped = 0
    start = time.monotonic()
    with Pool(workers) as pool:
        for rows, n_skipped in pool.imap(parse, batches(snapshot_path, slots)):
            slots.release()
            db.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", rows)
            loaded, skipped = loaded + len(rows), skipped + n_skipped
            if loaded // 100_000 != (loaded - len(rows)) // 100_000:
                db.commit()
                print(f"{loaded} pages, {skipped} skipped, {loaded / (time.monotonic() - start):.0f}/s", flush=True)
    db.commit()
    duplicates = db.execute(DEDUPE).rowcount
    db.execute("CREATE UNIQUE INDEX pages_page_id ON pages (page_id)")  # the key for later upserts by page
    db.commit()
    db.execute("PRAGMA journal_mode = WAL")  # crash-safe from here on, for updates
    pages = db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    db.close()
    print(f"done: {loaded} records loaded, {skipped} skipped, {duplicates} duplicates removed, "
          f"{pages} pages in {db_path}")
    return pages


if __name__ == "__main__":
    load(SNAPSHOT_PATH, DB_PATH)
