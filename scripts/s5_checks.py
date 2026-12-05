"""Stage 5 local checks 1-4 (STAGE5_SPEC.md, "Checks before the notebook is handed over"). Plumbing only.

1. reference exactness: on the 25 pilot patients the stage-5 engine's eeg / hr / mov / all experts reproduce the
   stage-3 pilot event sensitivities exactly (results/s3_detect.json), at 6 / 12 / 24 / 50 false per 24 h;
2. gate unit test on synthetic data (routing by state; tau > 1 when max beats mean);
3. merge limits of the numpy pool, and the numpy scorer reproduces the torch fit's loss;
4. leakage guard: an expert refuses to score a patient it was trained on.

usage: python scripts/s5_checks.py [--skip-ref] --out OUT_DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "kaggle"))
import stage5_engine as E5  # noqa: E402

ok_all = True


def report(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def check_ref(out):
    E5.configure(ROOT / "data" / "index", ROOT / "data" / "feat")
    res = E5.run_stage5("pilot25", out, run=("REF",), smoke=True)["REF"]
    s3 = json.loads((ROOT / "results" / "s3_detect.json").read_text())["sensitivity"]
    names = {"eeg": "eeg", "hr": "ecg", "mov": "mov", "all": "all"}
    rows = []
    for fa in ("6", "12", "24", "50"):
        for k, k3 in names.items():
            a, b = res["event"]["sensitivity"][fa][k]["all"], s3[fa][k3]["all"]
            rows.append((fa, k, a, b, a == b))
    bad = [r for r in rows if not r[4]]
    report("1 reference exactness (16 numbers)", not bad,
           "; ".join(f"{k}@{fa} {a:.4f} vs stage 3 {b:.4f}" for fa, k, a, b, _ in rows if fa == "24"))
    for r in bad:
        print("   mismatch", r)


def synth(n_pat=20, per=10000, K=2, seed=1, mode="route"):
    rng = np.random.default_rng(seed)
    n = n_pat * per
    pid = np.repeat(np.arange(1, n_pat + 1), per)
    y = (rng.random(n) < 0.05).astype(float)
    S = rng.normal(size=(n, 8))
    rest = (rng.random(n) < 0.5).astype(float)
    S[:, 7] = rest
    if mode == "route":
        zA = np.where(rest == 1, -3 + 6 * y + rng.normal(size=n), -3 + rng.normal(scale=2, size=n))
        zB = np.where(rest == 0, -3 + 6 * y + rng.normal(size=n), -3 + rng.normal(scale=2, size=n))
        Z = np.column_stack([zA, zB])
    else:                                   # each positive seen by one random expert only: max beats mean
        Z = -3 + rng.normal(size=(n, K))
        who = rng.integers(0, K, n)
        Z[np.arange(n), who] += 7 * y
    nw = 500
    pidw = np.repeat(np.arange(1, n_pat + 1), nw)
    Sw = rng.normal(size=(n_pat * nw, 8))
    Sw[:, 7] = (rng.random(n_pat * nw) < 0.5)
    Zw = -3 + rng.normal(size=(n_pat * nw, Z.shape[1]))
    mu, sd = S.mean(0), S.std(0)
    return Z, (S - mu) / sd, y, np.ones(n), pid, Zw, (Sw - mu) / sd, pidw, rest


def check_gate():
    Z, S, y, w, pid, Zw, Sw, pidw, rest = synth(mode="route")
    g = E5.fit_gate(Z, S, y, w, pid, Zw, Sw, pidw)
    G = np.exp(E5.gate_logg_np(g, S, 2))
    wA_rest, wB_act = float(G[rest == 1, 0].mean()), float(G[rest == 0, 1].mean())
    report("2a gate routes by state", wA_rest > 0.7 and wB_act > 0.7,
           f"weight on expert A when rest {wA_rest:.3f}, on B when active {wB_act:.3f}; tau {g['tau']:+.2f}, {g['n_iter']} iterations")
    # 3b: numpy scorer reproduces the torch loss
    zf = np.concatenate([E5.gate_score_np(g, Z[pid == p], S[pid == p], Zw[pidw == p], Sw[pidw == p]) for p in np.unique(pid)])
    yy = np.concatenate([y[pid == p] for p in np.unique(pid)])
    bce = float(np.mean(np.logaddexp(0, zf) - yy * zf))
    report("3b numpy scorer = torch fit", abs(bce - g["bce"]) < 1e-8, f"bce numpy {bce:.10f} vs torch {g['bce']:.10f}")
    # 2c: with the push loss the fit must still converge (not stall in the line search)
    gid = np.zeros(len(y), int)
    gid[y > 0] = np.arange(int((y > 0).sum())) // 10
    gp = E5.fit_gate(Z, S, y, w, pid, Zw, Sw, pidw, push=True, gid=gid)
    report("2c push-loss fit converges", gp["n_iter"] >= 20 and gp["bce"] < 1.1 * g["bce"] and gp["finite"],
           f"{gp['n_iter']} iterations, bce {gp['bce']:.5f} vs {g['bce']:.5f} without push")
    Z, S, y, w, pid, Zw, Sw, pidw, _ = synth(K=3, mode="max")
    g = E5.fit_gate(Z, S, y, w, pid, Zw, Sw, pidw, learn_aw=False)
    report("2b tau > 1 when max beats mean", g["tau"] > 1, f"tau {g['tau']:+.3f}")


def check_limits():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(50, 4)) * 3
    lg = rng.normal(size=(50, 4))
    logg = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    g = np.exp(logg)
    errs = dict(mean=np.abs(E5.pool_np(Z, logg, 1e-9) - (g * Z).sum(1)).max(),
                odds=np.abs(E5.pool_np(Z, logg, 1.0) - np.log((g * np.exp(Z)).sum(1))).max(),
                max=np.abs(E5.pool_np(Z, logg, 200.0) - Z.max(1)).max(),
                min=np.abs(E5.pool_np(Z, logg, -200.0) - Z.min(1)).max(),
                cont=np.abs(E5.pool_np(Z, logg, 0.999e-3) - E5.pool_np(Z, logg, 1.001e-3)).max())
    report("3a merge limits", errs["mean"] < 1e-5 and errs["odds"] < 1e-9 and errs["max"] < 0.05 and errs["min"] < 0.05
           and errs["cont"] < 1e-4, " ".join(f"{k} {v:.2e}" for k, v in errs.items()))


def check_leak():
    try:
        E5.expert_scores({"train": {"sub-002"}, "models": {}}, "sub-002", np.zeros((1, 66)), None)
        report("4 leakage guard", False, "no error raised")
    except AssertionError as e:
        report("4 leakage guard", True, f"raised: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-ref", action="store_true")
    a = ap.parse_args()
    check_limits()
    check_leak()
    check_gate()
    if not a.skip_ref:
        check_ref(Path(a.out))
    print("ALL CHECKS PASS" if ok_all else "SOME CHECKS FAILED")
