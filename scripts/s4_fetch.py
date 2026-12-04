"""Stage 4: fetch SeizeIT2 patients straight from the OpenNeuro bucket and build their feature tables.

Downloads each patient's EDF + events files (manifest/manifest.csv) in chunks of at most --chunk-gb,
builds Table A / Table B with the unchanged src/feats.py, deletes the raw files of the chunk, moves on.
Re-running skips patients whose two tables already exist. Ends with the integrity check of STAGE4_SPEC.md.

usage: python scripts/s4_fetch.py --subs unseen71 --raw /kaggle/temp/raw --feat /kaggle/working/feat
       [--jobs 4] [--workers 16] [--chunk-gb 10] [--reuse DIR_WITH_PARQUETS] [--keep-raw]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import s4lib as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", default="unseen71")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-gb", type=float, default=10.0)
    ap.add_argument("--reuse", default=None)
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args()
    subs = L.patient_set(a.subs)
    L.fetch_and_build(subs, a.raw, a.feat, a.chunk_gb, a.workers, a.jobs, a.reuse, a.keep_raw)
    info, ok = L.integrity(subs, a.feat)
    L.log("integrity:", json.dumps(info, default=str))
    (Path(a.feat) / "_integrity.json").write_text(json.dumps(info, indent=1, default=str))
    if info["missing"]:
        L.log(f"WARNING: {len(info['missing'])} patients have no feature tables and will be left out: {info['missing']}")


if __name__ == "__main__":
    main()
