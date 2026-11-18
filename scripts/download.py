"""Download selected SeizeIT2 (OpenNeuro ds005873) objects from the public S3 bucket.

usage: python scripts/download.py MANIFEST OUT_DIR REGEX [--subjects sub-001,sub-002] [--workers 8] [--dry]

Keeps the BIDS layout under OUT_DIR. Skips files already present with the right size.
Writes to a .part file first so an interrupted run never leaves a truncated file.
Standard library only.
"""
import argparse
import csv
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://s3.amazonaws.com/openneuro.org/"


def local_path(key: str, out_dir: Path) -> Path:
    """Short local layout: OUT/sub-001/sub-001_run-01_eeg.edf, OUT/participants.tsv.

    The BIDS path is too long for Windows' 260-character limit under this folder.
    """
    parts = key.split("/")
    name = parts[-1].replace("_ses-01_task-szMonitoring", "")
    if len(parts) > 2 and parts[1].startswith("sub-"):
        return out_dir / parts[1] / name
    return out_dir / name


def fetch(key: str, size: int, out_dir: Path) -> int:
    dest = local_path(key, out_dir)
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = BASE + urllib.parse.quote(key)
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, part.open("wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            if part.stat().st_size != size:
                raise IOError(f"size mismatch {part.stat().st_size} != {size}")
            part.replace(dest)
            return size
        except Exception as e:  # noqa: BLE001 - retry any transport error
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed {key}: {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out_dir")
    ap.add_argument("regex")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    rx = re.compile(a.regex)
    subs = {s for s in a.subjects.split(",") if s}
    todo = []
    for r in csv.DictReader(open(a.manifest, encoding="utf-8")):
        k = r["key"]
        if not rx.search(k):
            continue
        parts = k.split("/")
        if subs and (len(parts) < 2 or parts[1] not in subs):
            continue
        todo.append((k, int(r["size"])))
    total = sum(s for _, s in todo)
    print(f"selected {len(todo)} files, {total / 1e9:.3f} GB", flush=True)
    if a.dry:
        return

    out = Path(a.out_dir)
    done = 0
    got = 0
    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, k, s, out): k for k, s in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                got += f.result()
            except Exception as e:  # noqa: BLE001
                failed.append(str(e))
            done += 1
            if i % 200 == 0 or i == len(todo):
                dt = time.time() - t0
                print(f"{done}/{len(todo)} files, {len(failed)} failed, {got / 1e6:.1f} MB new, {got / 1e6 / max(dt, 1e-9):.1f} MB/s", flush=True)
            if len(failed) >= 20 and len(failed) == done:
                print("first 20 files all failed, stopping:", failed[0], flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                sys.exit(1)
    if failed:
        print(f"FAILED {len(failed)}:", *failed[:10], sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
