"""Stage 6, Researcher 2: preliminary GO/NO-GO experiments that change the DETECTOR (GPU for Idea 6).

  Idea 5  missing-modality robustness: modality-dropout augmentation of the LightGBM detector, tested with ECG, motion,
          one EEG channel or everything but EEG removed at test time; compared with the unchanged detector and with
          detectors retrained on the remaining modalities ("routing", the strong baseline).
  Idea 6  budget-aware loss: an MLP on the same 66 context features (+3 missing-block flags) trained with BCE versus
          BCE + lambda * top-push hinge (positives against the hardest q of the batch's negatives).
  Idea 8  one-shot template: documented blocker, no experiment (see BLOCKER_8).
Evaluation as in stages 3-5: out-of-fold scores on the 96 training patients, pooled cutoff at k false candidates per
24 h, event sensitivity, patient bootstrap of differences. Decision rules are fixed in RULES before any data is read.
"""
from __future__ import annotations

import math
import time
import traceback
from pathlib import Path

import numpy as np

import stage4_engine as E
import stage6_core as C
from folds import SEED

ENGINE_R2 = "stage6-R2 2026-12-05"
LEVELS = (6.0, 24.0)

COLS_ECG = E.ctx_cols(E.BLOCKS["ecg"])
COLS_MOV = E.ctx_cols(E.BLOCKS["mov"])
COLS_EEG1 = E.ctx_cols([i for i, c in enumerate(E.COLS) if c.startswith("e1_") or c == "slow1"])
COLS_NOT_EEG = sorted(set(COLS_ECG) | set(COLS_MOV))
SCENARIOS = {"none": [], "no_ecg": COLS_ECG, "no_mov": COLS_MOV, "no_eeg1": COLS_EEG1, "eeg_only": COLS_NOT_EEG}
DROP_P = (("ecg", COLS_ECG, 0.25), ("mov", COLS_MOV, 0.25), ("eeg1", COLS_EEG1, 0.15))   # remaining 0.35: no drop

RULES = {
    "Idea 5": [
        "Primary level 24 false / 24 h, secondary 6. Difference = augmented - unchanged detector, pooled event sensitivity, "
        "patient bootstrap 95 % interval.",
        "Cost: at scenario 'none' the augmented detector's lower bound must be > -0.02.",
        "Gain: >= +0.05 with lower bound > 0 in at least two of no_ecg, no_mov, no_eeg1, eeg_only at 24 / 24 h.",
        "Versus routing (detector retrained without the missing block): mean difference over the four scenarios >= -0.02.",
        "GO: cost, gain and routing. CONDITIONAL GO: cost and gain only (routing is as good: the cheaper single-model "
        "story is the contribution). NO-GO otherwise.",
    ],
    "Idea 6": [
        "Difference = MLP(BCE + top-push, best lambda chosen on 6 / 24 h) - MLP(BCE) at 24 / 24 h; the chosen lambda is "
        "reported with its own interval at both levels (selection noted as post hoc for the second level).",
        "GO: difference >= +0.03 with lower bound > 0 at 24 / 24 h AND the top-push MLP is within 0.02 of LightGBM-all "
        "(point estimate) or better.",
        "CONDITIONAL GO: difference >= +0.03 with lower bound > 0, but the MLP backbone stays > 0.02 below LightGBM "
        "(the loss works; the backbone is the limit).",
        "NO-GO otherwise.",
    ],
    "Idea 8": ["Not run: see BLOCKER_8."],
}

BLOCKER_8 = """Idea 8 (one-shot seizure template) is blocked, not tested:
1. Its only positive lead (the stage-5 one-shot result) was found post hoc; stage-5 E1, the pre-registered test, failed
   (difference -0.016, bar +0.05).
2. A confirmatory test needs patients not used to find the lead. On the training split all 96 patients were used;
   the only untouched patients are the locked test split sub-097..125, which this study does not open for exploration.
3. A new data source (another cohort with >= 2 seizures per patient) would be needed. No such source is attached.
Decision: NO-GO for now; revisit only with an external cohort or a pre-registered single use of the locked split."""


# ============================================================================ evaluation helpers
def eval_keys(REC, subs, keys, n_boot, pairs, seed):
    """Pooled event sensitivity (in-sample cutoff over out-of-fold scores, as stages 3-5) for each score key, and
    patient-bootstrap intervals of the given pairwise differences."""
    hours_of = {s: REC[s]["hours"] for s in subs}
    tabs = {}
    for k in keys:
        with C.timer("candidates"):
            Cs, _ = C.insample_candidates(REC, k, subs)
        tabs[k] = C.event_tables(Cs, subs)
    out = {"sens": {}, "diff": {}, "ci": {}}
    for fa in LEVELS:
        out["sens"][str(fa)] = {k: E.sens(tabs[k], subs, hours_of, fa)["all"] for k in keys}
        rng = np.random.default_rng(seed)
        _, dci = E.boot_sens(tabs, subs, hours_of, fa, {}, n_boot, rng, pairs)
        out["diff"][str(fa)] = {f"{a}-{b}": out["sens"][str(fa)][a] - out["sens"][str(fa)][b] for a, b in pairs}
        out["ci"][str(fa)] = {p: v["all"] for p, v in dci.items()}
    return out


def per_second_auc(REC, subs, keys, frac=0.05, seed=SEED):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y, P = [], {k: [] for k in keys}
    for s in subs:
        m = ~REC[s]["impd"] & (rng.random(REC[s]["n"]) < frac)
        m |= REC[s]["szm"] & ~REC[s]["impd"]
        y.append(REC[s]["szm"][m])
        for k in keys:
            P[k].append(REC[s][k][m])
    y = np.concatenate(y)
    return {k: float(roc_auc_score(y, np.concatenate(P[k]))) for k in keys}


# ============================================================================ Idea 5
def dropout_augment(X, seed=SEED):
    """Row-wise modality dropout on a copy of the training sample: ECG 0.25, motion 0.25, EEG channel 1 0.15, none 0.35.
    Dropped blocks become NaN (what LightGBM sees for a missing signal in the real data)."""
    rng = np.random.default_rng(seed + 5)
    X = X.copy()
    u = rng.random(len(X))
    lo = 0.0
    counts = {}
    for name, cols, p in DROP_P:
        m = (u >= lo) & (u < lo + p)
        X[np.ix_(np.flatnonzero(m), cols)] = np.nan
        counts[name] = int(m.sum())
        lo += p
    counts["none"] = int((u >= lo).sum())
    return X, counts


def blank(cols):
    def f(X):
        if cols:
            X[:, cols] = np.nan
        return X
    return f


def run_idea5(S, REC, subs, fmap, ev, cache_dir, M_all, n_boot=2000, smoke=False):
    res = {"rules": RULES["Idea 5"]}
    fr = C.fold_rows(S, fmap)
    with C.timer("idea5_augment"):
        Xa, res["dropout_counts"] = dropout_augment(S["X"])
    with C.timer("idea5_fit_aug"):
        M_aug = C.fit_rows(Xa, S["y"], S["w"], fr, ["all"], lambda: E.det_model(SEED))
    del Xa
    full = list(range(C.NF))
    route_cols = {sc: [c for c in full if c not in set(cols)] for sc, cols in SCENARIOS.items() if cols}
    with C.timer("idea5_fit_route"):
        M_route = C.fit_rows(S["X"], S["y"], S["w"], fr, list(route_cols), lambda: E.det_model(SEED),
                             cols_of=lambda d: route_cols[d])
    keys, pairs = [], []
    for sc, cols in SCENARIOS.items():
        with C.timer("idea5_score"):
            tf = blank(cols)
            C.score_patients(subs, REC, {"all": M_all}, fmap, ev, cache_dir, tag=f"base_{sc}_", transform=tf, dets=["all"])
            C.score_patients(subs, REC, M_aug, fmap, ev, cache_dir, tag=f"aug_{sc}_", transform=tf, dets=["all"])
            keys += [f"base_{sc}_all", f"aug_{sc}_all"]
            pairs.append((f"aug_{sc}_all", f"base_{sc}_all"))
            if sc in route_cols:
                C.score_patients(subs, REC, M_route, fmap, ev, cache_dir, tag="route_", transform=tf, dets=[sc],
                                 cols_of=lambda d: route_cols[d])
                for s in subs:
                    REC[s][f"route_{sc}_all"] = REC[s].pop(f"route_{sc}")
                keys.append(f"route_{sc}_all")
                pairs.append((f"aug_{sc}_all", f"route_{sc}_all"))
    with C.timer("idea5_eval"):
        ev5 = eval_keys(REC, subs, keys, n_boot, pairs, SEED + 71)
    res["eval"] = ev5
    with C.timer("idea5_auc"):
        res["per_second_auc"] = per_second_auc(REC, subs, keys)
    for s in subs:
        for k in keys:
            REC[s].pop(k, None)
    d24, c24 = ev5["diff"]["24.0"], ev5["ci"]["24.0"]
    lb = lambda p: (c24.get(p) or [-1, -1])[0]
    cost = lb("aug_none_all-base_none_all") > -0.02
    gains = [sc for sc in route_cols if d24[f"aug_{sc}_all-base_{sc}_all"] >= 0.05 and lb(f"aug_{sc}_all-base_{sc}_all") > 0]
    route = float(np.mean([d24[f"aug_{sc}_all-route_{sc}_all"] for sc in route_cols]))
    gain = len(gains) >= 2
    d = "GO" if (cost and gain and route >= -0.02) else ("CONDITIONAL GO" if (cost and gain) else "NO-GO")
    res["decision"] = dict(decision=d, criteria=dict(cost=cost, gain_scenarios=gains, gain=gain, mean_vs_routing=route))
    return res


# ============================================================================ Idea 6 (PyTorch, GPU if present)
def miss_flags(X):
    return np.stack([np.isnan(X[:, E.COLS.index("hr")]), np.isnan(X[:, E.COLS.index("acc_e")]),
                     np.isnan(X[:, E.COLS.index("e0_d")])], 1).astype(np.float32)


class Prep:
    """Median imputation + standardisation fitted on training rows only, plus 3 missing-block flags (69 inputs)."""

    def fit(self, X):
        self.med = np.nanmedian(X, 0).astype(np.float32)
        self.med[~np.isfinite(self.med)] = 0.0
        Z = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = Z.mean(0).astype(np.float32), (Z.std(0) + 1e-6).astype(np.float32)
        return self

    def __call__(self, X):
        Z = np.where(np.isnan(X), self.med, X)
        return np.hstack([(Z - self.mu) / self.sd, miss_flags(X)]).astype(np.float32)


def make_mlp(n_in=C.NF + 3, h=256):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1),
                         nn.Linear(h, 1))


def top_push(logit, y, q, margin=1.0):
    """Mean hinge over (positive, hard negative) pairs: hard negatives = the top-q share of the batch's negative logits."""
    import torch
    pos, neg = logit[y > 0.5], logit[y < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logit.sum() * 0.0
    k = max(1, int(math.ceil(q * neg.numel())))
    hard = torch.topk(neg, k).values
    return torch.relu(margin - pos[:, None] + hard[None, :]).mean()


def grad_scaler(enabled):
    import torch
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_mlp(X, y, w, lam, q, seed, device, epochs=15, bs=4096, lr=2e-3, use_amp=True):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make_mlp().to(device)          # one GPU: a 69-256-256-1 MLP gains nothing from DataParallel
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(math.ceil(len(y) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = grad_scaler(use_amp and device.type == "cuda")
    Xt = torch.from_numpy(X).to(device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    wt = torch.from_numpy(w.astype(np.float32)).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(len(y), generator=g).to(device)
        tot = 0.0
        net.train()
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                lg = net(Xt[idx]).squeeze(1)
            lg = lg.float()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lg, yt[idx], reduction="none") * wt[idx]).sum() / wt[idx].sum()
            if lam > 0:
                loss = loss + lam * top_push(lg, yt[idx], q)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += float(loss.detach())
        hist.append(tot / max(1, math.ceil(len(y) / bs)))
    net.eval()
    return net, hist


def predict_mlp(net, Z, device, bs=65536):
    import torch
    out = np.empty(len(Z), np.float32)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for i in range(0, len(Z), bs):
            out[i:i + bs] = torch.sigmoid(net(torch.from_numpy(Z[i:i + bs]).to(device)).float().squeeze(1)).cpu().numpy()
    return out


def run_idea6(S, REC, subs, fmap, ev, cache_dir, out_dir, n_boot=2000, smoke=False):
    import torch
    res = {"rules": RULES["Idea 6"]}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res["device"] = str(device)
    res["n_gpu_used"] = torch.cuda.device_count() if device.type == "cuda" else 0
    cfgs = {"bce": (0.0, 0.01), "tp0.5": (0.5, 0.01), "tp2": (2.0, 0.01), "tp2_q0.002": (2.0, 0.002), "tp2_q0.05": (2.0, 0.05)}
    epochs = 3 if smoke else 15
    fr = C.fold_rows(S, fmap)
    models, preps, res["train"] = {}, {}, {}
    for k in sorted(set(fr.tolist())):
        m = fr != k
        pp = Prep().fit(S["X"][m])
        preps[k] = pp
        Z = pp(S["X"][m])
        for name, (lam, q) in cfgs.items():
            t0 = time.perf_counter()
            with C.timer(f"idea6_train_{name}"):
                net, hist = train_mlp(Z, S["y"][m], S["w"][m], lam, q, SEED + k, device, epochs=epochs)
            models[(name, k)] = net
            res["train"][f"{name}_fold{k}"] = dict(loss=hist, sec=time.perf_counter() - t0)
            torch.save(net.state_dict(), Path(out_dir) / f"s6_R2_idea6_{name}_fold{k}.pt")
        del Z
        C.log("idea6 fold", k, "trained")
    t_inf, n_inf = 0.0, 0
    for s in subs:
        X = np.array(C.ctx_of(s, ev, cache_dir), dtype=np.float32)
        k = fmap[s]
        Z = preps[k](X)
        for name in cfgs:
            t0 = time.perf_counter()
            p = predict_mlp(models[(name, k)], Z, device)
            t_inf += time.perf_counter() - t0
            n_inf += len(Z)
            p[REC[s]["impd"]] = 0.0
            REC[s][f"mlp_{name}"] = p
        del X, Z
    res["inference_us_per_row"] = 1e6 * t_inf / max(n_inf, 1)
    res["params"] = int(sum(p.numel() for p in models[("bce", 0)].parameters())) if ("bce", 0) in models else None
    keys = ["all"] + [f"mlp_{n}" for n in cfgs]
    pairs = [(f"mlp_{n}", "mlp_bce") for n in cfgs if n != "bce"] + [(f"mlp_{n}", "all") for n in cfgs]
    with C.timer("idea6_eval"):
        ev6 = eval_keys(REC, subs, keys, n_boot, pairs, SEED + 81)
    res["eval"] = ev6
    res["per_second_auc"] = per_second_auc(REC, subs, keys)
    for s in subs:
        for n in cfgs:
            REC[s].pop(f"mlp_{n}", None)
    main = ("tp0.5", "tp2")                                 # the two pre-registered lambdas at q = 0.01
    best = max(main, key=lambda n: ev6["sens"]["6.0"][f"mlp_{n}"])
    d = ev6["diff"]["24.0"][f"mlp_{best}-mlp_bce"]
    lb = (ev6["ci"]["24.0"].get(f"mlp_{best}-mlp_bce") or [-1])[0]
    gap = ev6["sens"]["24.0"][f"mlp_{best}"] - ev6["sens"]["24.0"]["all"]
    works = d >= 0.03 and lb > 0
    dec = "GO" if (works and gap >= -0.02) else ("CONDITIONAL GO" if works else "NO-GO")
    res["decision"] = dict(decision=dec, criteria=dict(best_lambda=best, diff_vs_bce_24=d, lower_bound=lb, gap_vs_lightgbm_24=gap))
    return res


# ============================================================================ driver
def run_r2(subs_spec, out_dir, ev, cache_dir, ideas=("5", "6", "8"), smoke=False):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if smoke else 2000
    info, subs = E.integrity(E.patient_set(subs_spec))
    subs = C.guard(subs)
    fmap = C.fold_map(subs)
    R = dict(engine=ENGINE_R2, env=C.env6(extra=("stage6_r2.py",)), integrity=info, n_patients=len(subs), smoke=smoke,
             rules=RULES, results={}, errors={})
    with C.timer("sample_and_cache"):
        S, REC = C.build_sample(subs, ev, cache_dir, keep_aux=False)
    with C.timer("fit_base"):
        M = C.fit_fold_models(S, fmap, dets=("all",))
    with C.timer("score_base"):
        C.score_patients(subs, REC, M, fmap, ev, cache_dir)
    R["fingerprint_all"] = C.fingerprint(REC, subs, "all")
    C.log("fingerprint(all) =", R["fingerprint_all"], "(must equal Researcher 1's)")
    if "5" in ideas:
        try:
            with C.timer("idea5"):
                R["results"]["Idea 5"] = run_idea5(S, REC, subs, fmap, ev, cache_dir, M["all"], n_boot=n_boot, smoke=smoke)
        except Exception:  # noqa: BLE001
            R["errors"]["Idea 5"] = traceback.format_exc()
    if "6" in ideas:
        try:
            with C.timer("idea6"):
                R["results"]["Idea 6"] = run_idea6(S, REC, subs, fmap, ev, cache_dir, out, n_boot=n_boot, smoke=smoke)
        except Exception:  # noqa: BLE001
            R["errors"]["Idea 6"] = traceback.format_exc()
    if "8" in ideas:
        R["results"]["Idea 8"] = dict(rules=RULES["Idea 8"], blocker=BLOCKER_8,
                                      decision=dict(decision="NO-GO (blocked, not tested)", criteria={"tested": False}))
    R["timing_min"] = {k: round(v / 60, 2) for k, v in C.TIMES.items()}
    R["runtime_min"] = (time.time() - t0) / 60
    R["peak_rss_gb"] = C.peak_rss_gb()
    tag = "_smoke" if smoke else ""
    C.jdump(R, out / f"s6_R2_results{tag}.json")
    write_report_r2(R, out / f"s6_R2_decisions{tag}.md")
    return R, REC


def write_report_r2(R, path):
    tag = " (SMOKE RUN, not a result)" if R["smoke"] else ""
    env = R["env"]
    L = [f"# Stage 6, Researcher 2: GO/NO-GO report{tag}", "",
         f"{R['n_patients']} training patients, held-out-patient folds, seed {SEED}. {ENGINE_R2}. GPU: {env.get('n_gpu')} x "
         f"{', '.join(env.get('gpus') or ['none'])}. Runtime {R['runtime_min']:.0f} min, peak RAM {R['peak_rss_gb']:.1f} GB. "
         f"Fingerprint(all) `{R.get('fingerprint_all')}`.", ""]
    rows = []
    for idea in ("Idea 5", "Idea 6", "Idea 8"):
        if idea in R["errors"]:
            rows.append([idea, "**not completed** (error, see JSON)", "-"])
        elif idea in R["results"]:
            dd = R["results"][idea]["decision"]
            rows.append([idea, f"**{dd['decision']}**", ", ".join(f"{k}={v}" for k, v in dd["criteria"].items())])
    L += [C.md_table(["Idea", "Decision (pre-registered rule)", "Criteria"], rows), ""]
    for idea in ("Idea 5", "Idea 6"):
        r = R["results"].get(idea)
        if not r:
            continue
        e = r["eval"]
        L += [f"## {idea}", "", "Rules: " + " ".join(RULES[idea]), "",
              C.md_table(["Score"] + [f"Se @ {fa}/24h" for fa in LEVELS] + ["per-second AUROC"],
                         [[k] + [C.f3(e["sens"][str(fa)][k]) for fa in LEVELS] + [C.f3(r["per_second_auc"].get(k))]
                          for k in e["sens"]["24.0"]]), "",
              C.md_table(["Difference"] + [f"@ {fa}/24h (95 % CI)" for fa in LEVELS],
                         [[p] + [f"{e['diff'][str(fa)][p]:+.3f} ({C.fci(e['ci'][str(fa)].get(p))})" for fa in LEVELS]
                          for p in e["diff"]["24.0"]]), ""]
        if idea == "Idea 6":
            L += [f"Device {r['device']}, {r['n_gpu_used']} GPU(s) used; MLP parameters {r['params']}; inference "
                  f"{r['inference_us_per_row']:.2f} us per row (one second of recording).", ""]
    L += ["## Idea 8", "", BLOCKER_8, ""]
    if R["errors"]:
        L += ["## Errors", ""] + [f"- {k}: `{v.strip().splitlines()[-1]}`" for k, v in R["errors"].items()]
    L += ["", "Timing (min): " + ", ".join(f"{k} {v}" for k, v in R["timing_min"].items())]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
