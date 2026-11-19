"""Stage 2 summary: every test against its pre-fixed bar, and the mechanical decision per proposal.

Reads results/s2_r0.json, s2_p1.json, s2_p2.json, s2_shortcuts.json (STAGE2_SPEC.md) and writes
results/s2_summary.md and results/s2_decisions.json. Written before any stage-2 result was seen;
it only restates the bars and decision rules of STAGE2_SPEC.md.

usage: python scripts/s2_summary.py [RESULTS_DIR]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
NOTES_MARK = "## Notes added after seeing the results (post hoc)"


def rd(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def ci(c):
    return "n/a" if not c else f"{c[0]:.3f} to {c[1]:.3f}"


def pf(b):
    return "**pass**" if b else "fail"


def main():
    r0, p1, p2, sc = rd("s2_r0.json"), rd("s2_p1.json"), rd("s2_p2.json"), rd("s2_shortcuts.json")
    rows = []          # (test, bar, number, interval, verdict)

    # ---- R0
    if r0:
        bad = [c["check"] for c in r0["checks"] if not c["ok"]]
        cnt = {c["check"]: c["rebuild"] for c in r0["checks"] if c["rule"] == "equal"}
        rows.append(("R0 rebuild reproduces pilot", "counts equal; AUROC and gains within 0.02",
                     f"{len(r0['checks']) - len(bad)} of {len(r0['checks'])} checks within bar "
                     f"({cnt.get('P1 candidates')} candidates, {cnt.get('P1 true candidates')} true); detail in [s2_r0.md](s2_r0.md)"
                     + (f"; off: {', '.join(bad)}" if bad else ""),
                     "", "**reproduced**" if r0["pass_"] else f"not reproduced ({len(bad)} of {len(r0['checks'])} checks off)"))

    dec = {}
    # ---- P1
    if p1:
        t1 = p1["t1_primary"]
        rows.append(("T1 clean-baseline postictal test (P1)", "within-fold AUROC >= 0.70, lower bound > 0.60, above all 20 shuffles",
                     f"{f3(t1['within_fold'])} ({t1['n_true']} true, {t1['n_false']} false); shuffles >= real: {t1['n_shuffles_at_least_real']}/{len(t1['shuffle_null'])}",
                     ci(t1["ci95"]), pf(t1["pass"])))
        fias = p1["t1_secondary"].get("focal impaired awareness")
        if fias:
            rows.append(("T1 secondary: focal impaired awareness only", "same AUROC bar (>= 0.70, lower bound > 0.60)",
                         f"{f3(fias['within_fold'])} ({fias['n_true']} true)", ci(fias["ci95"]), pf(fias["passes_primary_bar"])))
        t2 = p1["t2"]
        i30 = t2["sensitivity"].index(0.3)
        rows.append(("T2 false alarms cut at 30% sensitivity (P1)", ">= 30% fewer per 24 h vs best reference, lower bound > 0",
                     f"{f3(t2['reduction'][i30])} (reference: {t2['reference']})", ci(t2["reduction_ci95"][i30]), pf(t2["pass"])))
        mh = p1["t3"].get("missed_d_hr")
        rows.append(("T3 heart rate on missed seizures (P1)", "AUROC >= 0.70, lower bound > 0.60, >= 50 missed seizures",
                     "n/a" if not mh else f"{f3(mh['auroc'])} ({mh['n_seizures']} missed seizures, {mh['n_controls']} controls)",
                     ci(mh and mh["ci95"]), pf(p1["t3"]["pass"])))
        fias_ok = bool(fias and fias["passes_primary_bar"])
        if t1["pass"] or (fias_ok and t2["pass"]):
            dec["P1"] = ("go", "T1 passes" if t1["pass"] else "FIAS-only T1 passes the bar and T2 passes")
        elif p1["t3"]["pass"]:
            dec["P1"] = ("reframe", "only T3 passes: reframe P1 around an ECG-led seizure state")
        else:
            dec["P1"] = ("no-go", "T1 fails; FIAS-only " + ("passes" if fias_ok else "fails") + " its bar; T2 "
                         + ("passes" if t2["pass"] else "fails") + "; T3 fails: shelve P1")

    # ---- P2
    if p2:
        for name, label in (("norm", "patient-normalised"), ("short", "short-horizon")):
            s = p2["sets"][name]
            parts = []
            for c in ("lin", "gbm"):
                for part in ("all", "lead"):
                    parts.append(f"{c} {part}: gain {s[c][part]['gain']:+.3f}, timing {s[c][f'{part}_timing_gain']:+.3f}, "
                                 f"shifts >= real {s[c][f'{part}_n_shifts_at_least_real']}/20")
            rows.append((f"T4 {label} physiology (P2)", "real gain above >= 19 of 20 shifts and timing gain > 0, both models, all and lead-only",
                         "; ".join(parts), "", pf(s["pass"])))
        dec["P2"] = ("go", "T4 passes for at least one feature set") if p2["pass_any"] else \
            ("no-go", "T4 fails for both feature sets: close P2 as a modelling paper, move its events-only findings into P5")

    # ---- P3 / P5 / P4
    if sc:
        t6 = sc["t6"]
        pr, ls, fk = t6["primary"], t6["label_shift_120min"], t6["fake_seizures"]
        p5 = t6["p5_premise"]
        rows.append(("T6a random-split AUROC (P5)", ">= 0.75", f"{f3(pr['random_split_auroc'])} ({pr['n_lead_seizures']} lead seizures)", "",
                     pf(p5["a_random_ge_0p75"])))
        rows.append(("T6b patient-split drop (P5)", "random minus patient split >= 0.10",
                     f"{f3(pr['random_split_auroc'] - pr['patient_split_auroc'])} (patient split {f3(pr['patient_split_auroc'])})", "",
                     pf(p5["b_patient_drop_ge_0p10"])))
        rows.append(("T6c label-shifted or fake-seizure random split (P5)", "max of the two >= 0.70",
                     f"label shift {f3(ls['random_split_auroc'])}; fake seizures {f3(fk['random_split_auroc_mean'])} (mean of {len(fk['replicates'])})",
                     "", pf(p5["c_shift_or_fake_ge_0p70"])))
        p3 = t6["p3_premise"]
        rows.append(("T6 shortcut-only random split (P3)", ">= 0.65", f3(t6["shortcut_only"]["random_split_auroc"]), "",
                     pf(p3["shortcut_random_ge_0p65"])))
        ip = t6["identity_probe"]
        rows.append(("T6 identity probe (P3)", "balanced accuracy >= 0.20", f"{f3(ip['balanced_accuracy'])} (chance {f3(ip['chance'])}, {ip['n_patients']} patients)",
                     "", pf(p3["identity_bal_acc_ge_0p20"])))
        t7 = sc["t7"]
        rows.append(("T7 detection leakage (P4)", "random-split AUROC >= patient split + 0.10",
                     f"random {f3(t7['random_split_auroc'])}, patient {f3(t7['patient_split_auroc'])}, gap {f3(t7['gap'])}", "", pf(t7["pass"])))
        dec["P5"] = ("go", "P5 premise passes (a, b and c)") if p5["pass"] else \
            ("no-go", "P5 premise fails: " + ", ".join(k[0] for k in ("a_random_ge_0p75", "b_patient_drop_ge_0p10", "c_shift_or_fake_ge_0p70") if not p5[k]) + " not met")
        if "P2" in dec:
            p2go = dec["P2"][0] == "go"
            why = [("P2 full run triggered" if p2go else "P2 full run not triggered"),
                   ("P3 premise passes" if p3["pass"] else "P3 premise fails")]
            dec["P3"] = ("go" if (p2go and p3["pass"]) else "no-go", "; ".join(why))
        dec["P4"] = ("go", "T7 passes") if t7["pass"] else ("pending T8", "T7 fails; P4 now depends on T8 (CHB-MIT event budget), which needs the local CHB-MIT files")

    md = ["# Stage 2 summary", "",
          "Every test against the bar fixed in [STAGE2_SPEC.md](../STAGE2_SPEC.md) before it was run. 25 training patients,",
          "held-out patient folds (`src/folds.py`), patient-bootstrap intervals (2,000 draws), seed 20261118.",
          "Generated by `scripts/s2_summary.py` from `results/s2_r0.json`, `s2_p1.json`, `s2_p2.json`, `s2_shortcuts.json`.", "",
          "| Test | Bar | Result | 95% interval | Verdict |", "| --- | --- | --- | --- | --- |"]
    md += [f"| {a} | {b} | {c} | {d or '-'} | {e} |" for a, b, c, d, e in rows]
    md += ["", "## Decisions (rules of STAGE2_SPEC.md applied mechanically)", "", "| Proposal | Full 96-patient run | Reason |", "| --- | --- | --- |"]
    md += [f"| {k} | {v[0]} | {v[1]} |" for k, v in sorted(dec.items())]
    # a hand-written section starting with NOTES_MARK (post hoc observations) survives regeneration
    old = (R / "s2_summary.md").read_text(encoding="utf-8") if (R / "s2_summary.md").exists() else ""
    tail = old[old.index(NOTES_MARK):] if NOTES_MARK in old else ""
    (R / "s2_summary.md").write_text("\n".join(md) + "\n" + ("\n" + tail if tail else ""), encoding="utf-8", newline="\n")
    (R / "s2_decisions.json").write_text(json.dumps({k: dict(decision=v[0], reason=v[1]) for k, v in dec.items()}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
