"""Stage 2, R0: does the rebuild reproduce the pilot? (STAGE2_SPEC.md)

Compares the rerun outputs in results/r0/ (p1.json, p2phys.json) with the pilot's committed
results/p1.json and results/p2phys.json. Writes results/s2_r0.json and results/s2_r0.md.

usage: python scripts/s2_r0_check.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TOL = 0.02


def main():
    pilot1, new1 = json.loads((R / "p1.json").read_text()), json.loads((R / "r0" / "p1.json").read_text())
    pilot2, new2 = json.loads((R / "p2phys.json").read_text()), json.loads((R / "r0" / "p2phys.json").read_text())
    rows = [
        ("P1 candidates", pilot1["n_candidates"], new1["n_candidates"], "equal"),
        ("P1 true candidates", pilot1["n_true"], new1["n_true"], "equal"),
        ("P1 detector per-second AUROC", pilot1["detector_second_auroc"], new1["detector_second_auroc"], "tol"),
        ("P1 kill test within-fold AUROC (post)", pilot1["kill_test"]["post"]["within_fold"], new1["kill_test"]["post"]["within_fold"], "tol"),
        ("P2 M3 vs M2, logistic (bits)", pilot2["main"]["lin"]["M3_vs_M2"]["gain"], new2["main"]["lin"]["M3_vs_M2"]["gain"], "tol"),
        ("P2 M3 vs M2, LightGBM (bits)", pilot2["main"]["gbm"]["M3_vs_M2"]["gain"], new2["main"]["gbm"]["M3_vs_M2"]["gain"], "tol"),
        ("P2 timing-specific gain, logistic", pilot2["shift_null"]["lin"]["timing_specific_gain"], new2["shift_null"]["lin"]["timing_specific_gain"], "tol"),
        ("P2 timing-specific gain, LightGBM", pilot2["shift_null"]["gbm"]["timing_specific_gain"], new2["shift_null"]["gbm"]["timing_specific_gain"], "tol"),
    ]
    out, ok_all = [], True
    for name, a, b, rule in rows:
        ok = (a == b) if rule == "equal" else abs(a - b) <= TOL
        ok_all &= ok
        out.append(dict(check=name, pilot=a, rebuild=b, rule=rule, ok=bool(ok)))
    res = dict(pass_=bool(ok_all), tolerance=TOL, checks=out)
    (R / "s2_r0.json").write_text(json.dumps(res, indent=1))
    md = ["# Stage 2, R0: rebuild vs pilot", "",
          f"Verdict: **{'reproduced' if ok_all else 'NOT reproduced'}** (counts must match exactly, other values within {TOL}).", "",
          "| Check | Pilot | Rebuild | OK |", "| --- | --- | --- | --- |"]
    for r in out:
        f = (lambda v: f"{v:.3f}" if isinstance(v, float) else str(v))
        md.append(f"| {r['check']} | {f(r['pilot'])} | {f(r['rebuild'])} | {'yes' if r['ok'] else 'no'} |")
    if not ok_all:
        md += ["", "Per STAGE2_SPEC.md, stage-2 numbers are reported against the rebuild and this difference is stated."]
    (R / "s2_r0.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
