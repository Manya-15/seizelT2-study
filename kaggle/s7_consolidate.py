"""Merge the three stage-7 session zips into STAGE7_REPORT.md and results/s7/ (standalone: no study code imported).

usage: python kaggle/s7_consolidate.py <s7_S1_results.zip> [<s7_S2_results.zip>] [<s7_S3_results.zip>] [--out results/s7]
                                       [--report STAGE7_REPORT.md]

Any subset of sessions works; missing sessions show as "pending". The final recommendations follow the mapping fixed
in RULES7S ("Final mapping") before the runs.
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"s7_S[123]_[A-Za-z0-9_.\-]+\.(json|csv|csv\.gz|md|png)")
SIDS = ("S1", "S2", "S3")


def load(paths, out):
    """Copy each input's result files to out/raw/<input name>/ and merge the results JSONs per session (a session run
    twice with complementary RUN_PARTS gives two zips: their parts are merged; a part present in both is taken from the
    later input, with a note)."""
    R, copied, notes = {}, [], []
    for p in map(Path, paths):
        dest = out / "raw" / p.stem
        dest.mkdir(parents=True, exist_ok=True)
        if p.is_dir():
            members = [(f.name, f.read_bytes) for f in p.iterdir() if NAME.fullmatch(f.name)]
        else:
            z = zipfile.ZipFile(p)
            members = [(Path(n).name, (lambda n=n, z=z: z.read(n))) for n in z.namelist() if NAME.fullmatch(Path(n).name)]
        for name, read in members:
            data = read()
            (dest / name).write_bytes(data)
            copied.append(f"raw/{p.stem}/{name}")
            m = re.fullmatch(r"s7_(S[123])_results(_smoke)?\.json", name)
            if not m:
                continue
            r = json.loads(data.decode("utf-8"))
            sid = m.group(1)
            if sid not in R:
                R[sid] = r
                continue
            old = R[sid]
            dup = sorted(set(old["results"]) & set(r["results"]))
            if dup:
                notes.append(f"{sid}: parts {dup} present in two inputs; the later input ({p.name}) is used")
            old["results"].update(r["results"])
            old["errors"] = {k: v for k, v in {**old.get("errors", {}), **r.get("errors", {})}.items() if k not in old["results"]}
            old["runtime_min"] = old.get("runtime_min", 0) + r.get("runtime_min", 0)
            old["peak_rss_gb"] = max(old.get("peak_rss_gb", 0), r.get("peak_rss_gb", 0))
            old["merged_from_runs"] = old.get("merged_from_runs", 1) + 1
            for k in ("baseline_check", "fold_map_sha", "subjects", "config", "env"):
                if json.dumps(old.get(k), sort_keys=True, default=str) != json.dumps(r.get(k), sort_keys=True, default=str):
                    notes.append(f"{sid}: '{k}' differs between its two runs")
    return R, sorted(set(copied)), notes


def rerender(R, out):
    """Session reports and rule R recomputed from the (merged) results with the notebooks' own code; falls back to the
    reports inside the zips if the study code cannot be imported."""
    import sys
    for d in (ROOT / "kaggle", ROOT / "src"):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    try:
        import stage7_sessions as SS
    except Exception as e:  # noqa: BLE001
        print("could not import stage7_sessions (", repr(e), "): using the reports inside the zips")
        return False
    for sid, r in R.items():
        if sid == "S3":
            r["robustness"] = SS.robustness(r["results"])
        r["decisions"] = {p: (x or {}).get("decision") for p, x in r["results"].items()}
        SS.write_session_report(r, out / f"s7_{sid}_decisions_merged{'_smoke' if r.get('smoke') else ''}.md")
    return True


def dec(R, sid, part, key="decision"):
    r = ((R.get(sid) or {}).get("results") or {}).get(part)
    if r is None:
        return None
    d = r.get("decision")
    return d.get(key) if isinstance(d, dict) else d


def integrity(R):
    rows, notes = [], []
    for sid in SIDS:
        r = R.get(sid)
        if not r:
            rows.append([sid, "pending", "", "", "", "", "", ""])
            continue
        env = r.get("env", {})
        rows.append([sid, "smoke" if r.get("smoke") else ("MODIFIED" if r.get("modified_config") else "pre-registered"),
                     r.get("n_patients"), f"{r.get('runtime_min', float('nan')):.0f}", f"{r.get('peak_rss_gb', float('nan')):.1f}",
                     env.get("n_gpu", 0), ", ".join(r.get("errors") or {}) or "none", r.get("fold_map_sha", "")])
    table = md_table(["Session", "Run", "Patients", "Runtime (min)", "Peak RAM (GB)", "GPUs found", "Parts with errors",
                      "Fold map"], rows)
    have = [R[s] for s in SIDS if s in R]
    checks = []
    if len(have) >= 2:
        same = lambda f: len({json.dumps(f(r), sort_keys=True, default=str) for r in have}) == 1
        checks.append(("same patients", same(lambda r: r.get("subjects"))))
        checks.append(("same fold map", same(lambda r: r.get("fold_map_sha"))))
        checks.append(("same code (file hashes)", same(lambda r: {k: v for k, v in r.get("env", {}).items() if k.startswith("sha256_")
                                                                   and k not in ("sha256_stage7_sessions.py",)})))
        checks.append(("same library versions", same(lambda r: {k: r.get("env", {}).get(k) for k in ("numpy", "pandas", "lightgbm", "scipy")})))
        checks.append(("same configuration (bootstrap sizes aside)",
                       same(lambda r: {k: v for k, v in r.get("config", {}).items() if k not in ("n_boot", "B_cal")})))
        bc = [r.get("baseline_check") or {} for r in have]
        auc = [b.get("per_second_auc_all") for b in bc if b.get("per_second_auc_all") is not None]
        se = [b.get("b0_k24_se_pooled_all") for b in bc if b.get("b0_k24_se_pooled_all") is not None]
        if auc:
            checks.append((f"baseline `all` per-second AUROC within 0.005 ({', '.join(f'{x:.4f}' for x in auc)})", max(auc) - min(auc) <= 0.005))
        if se:
            checks.append((f"baseline `all` B0 k=24 sensitivity within 0.01 ({', '.join(f'{x:.3f}' for x in se)})", max(se) - min(se) <= 0.01))
        fps = {b.get("fingerprint_all") for b in bc}
        notes.append(f"Fingerprints of the baseline scores: {sorted(map(str, fps))} (information only: they differ across "
                     "Kaggle machines, see stage 6).")
    lines = [f"- {'OK' if ok else '**NOT OK**'}: {name}" for name, ok in checks] + [f"- {n}" for n in notes]
    if any(r.get("smoke") for r in have):
        lines.append("- **Smoke run(s) present: nothing here is a result.**")
    if any(r.get("modified_config") for r in have):
        lines.append("- **A session ran with a modified configuration: it is not the pre-registered run.**")
    return table, "\n".join(lines) if lines else "_Only one session present: no cross-session checks._"


def component_status(s2, rob):
    if s2 is None:
        return "undecided (S2 missing)"
    if s2 != "PASS":
        return "not retained (failed its S2 rule; S3 variants never rescue a failure)"
    if rob in (None, "incomplete"):
        return "undecided (S3 missing or incomplete)"
    return "retained as a supporting component" if rob == "ROBUST" else "not retained (fragile: passed S2, not robust in S3)"


def recommendations(R):
    a = ((R.get("S2") or {}).get("results") or {}).get("A", {}).get("decision", {}) if R.get("S2") else {}
    rob = {k: v.get("verdict") for k, v in ((R.get("S3") or {}).get("robustness") or {}).items()}
    st = {c: component_status(a.get(f"A-{c}") if a else None, rob.get(c)) for c in ("onset", "hn1", "hn3")}
    t1, t3 = dec(R, "S1", "T1"), dec(R, "S1", "T3")
    if t1 is None and t3 is None:
        tta = "undecided (S1 missing)"
    elif "PASS" in (t1, t3):
        tta = "Integrate into Idea 1 as a co-endpoint, with its own results section"
    else:
        tta = "Integrate into Idea 1 as a descriptive co-endpoint (no modality or post-processing latency result)"
    tta += f"; onset weighting: {st['onset']}"
    kept = [c for c in ("hn1", "hn3") if st[c].startswith("retained")]
    if kept:
        tp = f"Supporting component only: gradient-boosting hard negatives ({', '.join(kept)}); the MLP top-push loss stays discarded"
    elif any(s.startswith("undecided") for s in (st["hn1"], st["hn3"])):
        tp = "Undecided: " + "; ".join(f"{c}: {st[c]}" for c in ("hn1", "hn3"))
    else:
        tp = "Discard in every form (" + "; ".join(f"{c}: {st[c]}" for c in ("hn1", "hn3")) + ")"
    lines = [f"- **Time-to-alarm (Idea 7):** {tta}.", f"- **Top-push (Idea 6):** {tp}.",
             f"- **Idea 1 core (context):** V: {dec(R, 'S1', 'V') or 'pending'}; M: {dec(R, 'S1', 'M', 'M') or 'pending'}; "
             f"M-B2: {dec(R, 'S1', 'M', 'M-B2') or 'pending'}.",
             f"- **Combined arm `full`:** {a.get('A-full', 'pending') if a else 'pending'} (only meaningful if both components are retained)."]
    return "\n".join(lines), st


def decisions_table(R, st):
    rows = [["V (Idea 1 v2 vs v1)", "S1", dec(R, "S1", "V") or "pending"],
            ["M (v2 vs B0 at matched rate)", "S1", dec(R, "S1", "M", "M") or "pending"],
            ["M-B2 (tail model needed?)", "S1", dec(R, "S1", "M", "M-B2") or "pending"],
            ["SENS", "S1", "descriptive" if dec(R, "S1", "SENS") else "pending"],
            ["T1 (latency by modality)", "S1", dec(R, "S1", "T1") or "pending"],
            ["T3 (latency of post-processors)", "S1", dec(R, "S1", "T3") or "pending"]]
    a = ((R.get("S2") or {}).get("results") or {}).get("A", {}).get("decision", {}) if R.get("S2") else {}
    for k in ("A-onset", "A-hn1", "A-hn3", "A-full"):
        rows.append([k, "S2", a.get(k, "pending") if a else "pending"])
    rb = (R.get("S3") or {}).get("robustness") or {}
    for c in ("onset", "hn1", "hn3"):
        v = rb.get(c)
        rows.append([f"R ({c})", "S3", f"{v['verdict']} ({v['n_favourable']} of {len(v['rows'])} favourable)" if v else "pending"])
    for c in ("onset", "hn1", "hn3"):
        rows.append([f"Final: {c}", "S2 + S3", st[c]])
    return md_table(["Rule", "Session", "Decision"], rows)


def sections(out, R):
    """Split each session report into its part sections."""
    sec = {}
    for sid in SIDS:
        r = R.get(sid)
        if not r:
            continue
        tag = "_smoke" if r.get("smoke") else ""
        p = out / f"s7_{sid}_decisions_merged{tag}.md"
        if not p.exists():
            found = sorted(out.glob(f"raw/*/s7_{sid}_decisions{tag}.md"))
            if not found:
                continue
            p = found[-1]
        for chunk in p.read_text(encoding="utf-8").split("\n## ")[1:]:
            head = chunk.split(".", 1)[0].split(" ", 1)[0]
            sec[(sid, head)] = "### " + chunk.strip()
    return sec


def anchor_check(R):
    try:
        a, v = R["S2"]["results"]["A"], R["S3"]["results"]["VAR"]
    except (KeyError, TypeError):
        return ""
    rows = []
    for arm, scheme, k, m, f in (("onset", "b0", "6.0", "tta_paired_median", "{:+.1f}"), ("hn3", "evt", "2.0", "se_pw", "{:+.3f}"),
                                  ("hn3", "b0", "2.0", "se_pooled", "{:+.3f}")):
        x2, x3 = a[f"{scheme}_vs_all"][arm][k], v[f"{scheme}_vs_base"][arm][k]
        fmt = lambda x: (f.format(x["diff"][m]) + " (" + ", ".join(f.format(c) for c in (x.get("ci") or {}).get(m, [float("nan")] * 2)) + ")")
        rows.append([arm, f"{scheme} k={k}", m, fmt(x2), fmt(x3)])
    return ("### Anchor check: the primary arms rerun in S3 (another machine)\n\n"
            + md_table(["Arm", "Threshold", "Measure", "S2 (arm − all)", "S3 VAR anchor (arm − all)"], rows)
            + "\n\nSmall differences are expected from hardware; a change of sign would mean S2's result does not reproduce.")


def merge_csv(out, smoke):
    tag = "_smoke" if smoke else ""
    for kind in ("metrics", "comparisons"):
        parts = [pd.read_csv(f).assign(source=f.parent.name) for f in sorted(out.glob(f"raw/*/s7_S?_{kind}{tag}.csv"))]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out / f"s7_all_{kind}{tag}.csv", index=False)


def md_table(header, rows):
    L = ["| " + " | ".join(map(str, header)) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "results" / "s7"))
    ap.add_argument("--report", default=None, help="report path (default STAGE7_REPORT.md at the repo root)")
    args = ap.parse_args()
    out = Path(args.out)
    R, copied, notes = load(args.inputs, out)
    if not R:
        raise SystemExit("no s7_S*_results*.json found in the inputs")
    smoke = any(r.get("smoke") for r in R.values())
    merge_csv(out, smoke)
    rerender(R, out)
    for sid, r in R.items():
        (out / f"s7_{sid}_results_merged{'_smoke' if smoke else ''}.json").write_text(
            json.dumps(r, indent=1, default=str), encoding="utf-8")
    table, cons = integrity(R)
    if notes:
        cons += "\n" + "\n".join(f"- {x}" for x in notes)
    rec, st = recommendations(R)
    sec = sections(out, R)
    pick = lambda keys: "\n\n".join(sec[k] for k in keys if k in sec) or "_pending_"
    fill = {
        "SMOKE_TAG": " (SMOKE RUN, not a result)" if smoke else "",
        "STATUS": "sessions present: " + ", ".join(s for s in SIDS if s in R) + "; pending: " + (", ".join(s for s in SIDS if s not in R) or "none"),
        "INPUTS": ", ".join(f"`{Path(p).name}`" for p in args.inputs),
        "INTEGRITY_TABLE": table, "CONSISTENCY": cons, "RECOMMENDATIONS": rec, "DECISIONS_TABLE": decisions_table(R, st),
        "S1_THRESHOLD": pick([("S1", "V"), ("S1", "M"), ("S1", "SENS")]),
        "TTA": pick([("S1", "T1"), ("S1", "T3")]) + "\n\nThe onset-weighting arm (time-to-alarm as a training signal) is in section 6.",
        "S2": pick([("S2", "A")]), "S3": pick([("S3", h) for h in ("VAR", "SEED", "SPLIT", "EEG", "R")]),
        "ANCHOR_CHECK": anchor_check(R),
        "FILES": "\n".join(f"- `{out.name}/{n}`" for n in sorted(f.name for f in out.glob("s7_*")) + copied),
    }
    text = (ROOT / "STAGE7_REPORT_TEMPLATE.md").read_text(encoding="utf-8")
    for k, v in fill.items():
        text = text.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", text)
    assert not left, left
    dest = Path(args.report) if args.report else ROOT / ("STAGE7_REPORT_smoke.md" if smoke else "STAGE7_REPORT.md")
    dest.write_text(text, encoding="utf-8")
    print("wrote", dest, "and", out)


if __name__ == "__main__":
    main()
