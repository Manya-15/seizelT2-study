"""Stage 6, Researcher 2b: Idea 4 pilot, self-supervised cross-modal (EEG <-> ECG) encoder on raw signals.

Pipeline
  1. Download each patient's EDF files (OpenNeuro), build the frozen feature tables (needed for the LightGBM
     comparators) and, from the same raw files, a 64 Hz signal file: EEG (2 behind-the-ear channels) and ECG, filtered
     as in the SeizeIT2 literature (zero-phase 4th-order Butterworth: EEG 0.5 Hz high-pass, 60 Hz low-pass, 49.5-50.5 Hz
     band-stop; ECG 0.5-40 Hz band-pass), polyphase-resampled 256 -> 64 Hz, fixed scaling (EEG / 50 uV, ECG / 500 uV,
     clipped at +-10). Raw files are deleted chunk by chunk.
  2. One 10-s window per feature row t, covering seconds [t-8, t+2) of the same run (the feature row's own 2-s window
     ends at t+2, so neither side sees later data than the other). Each run is stored with 8 s of zeros before and 2 s
     after, so the window of row t starts at sample 64 * (t + 10 * j), j = the run's position.
  3. Encoders (per modality): Conv1d stack (x16 downsampling) + GRU(64). Pretraining: CLIP-style InfoNCE between the
     EEG and the ECG embedding of the same window (temperature 0.1), on unlabelled windows of the training folds only.
  4. Variants, supervised on the training folds' labelled windows (all seizure seconds + 1 % of seconds outside the
     near-seizure zone, weights as the LightGBM detector): A scratch, B SSL + linear probe (encoders frozen),
     C SSL + fine-tune. Comparators: LightGBM all and LightGBM eeg trained on the same training folds.
  5. Every second of the held-out pilot fold's patients is scored; pooled event sensitivity at 6 and 24 false / 24 h,
     patient bootstrap of the differences, per-second AUROC, inference time.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import stage4_engine as E
import stage6_core as C
from folds import SEED

ENGINE_SSL = "stage6-R2b 2026-12-05"
FS, FS_LO, DEC = 256, 64, 4
PRE_S, POST_S = 8, 2
WIN = (PRE_S + POST_S) * FS_LO          # 640 samples per window
EEG_SCALE, ECG_SCALE, CLIP = 50.0, 500.0, 10.0
LEVELS = (6.0, 24.0)

RULES = {
    "Idea 4": [
        "Pilot on the held-out fold(s) in PILOT_FOLDS (default fold 0, about 19 patients); pooled event sensitivity "
        "at 24 / 24 h primary, 6 / 24 h secondary; patient bootstrap 95 % intervals.",
        "SSL benefit: C (SSL + fine-tune) - A (scratch) >= +0.05 with lower bound > 0 at 24 / 24 h.",
        "Competitive: C - LightGBM-all >= -0.02 (point estimate) at 24 / 24 h.",
        "GO: benefit and competitive. CONDITIONAL GO: C - A >= +0.03 and C - LightGBM-eeg >= 0 (point estimates): "
        "run all five folds before deciding. NO-GO otherwise.",
    ]
}


# ============================================================================ raw signals -> 64 Hz files
def _sos():
    from scipy import signal
    return dict(eeg=[signal.butter(4, 0.5, "highpass", fs=FS, output="sos"), signal.butter(4, 60.0, "lowpass", fs=FS, output="sos"),
                     signal.butter(4, (49.5, 50.5), "bandstop", fs=FS, output="sos")],
                ecg=[signal.butter(4, (0.5, 40.0), "bandpass", fs=FS, output="sos")])


def _clean(x, sos, scale):
    from scipy import signal
    x = np.asarray(x, np.float64)
    bad = ~np.isfinite(x)
    if bad.all() or len(x) < 3 * FS:
        return np.zeros(len(x) // DEC, np.float32), False
    x[bad] = 0.0
    for s in sos:
        x = signal.sosfiltfilt(s, x)
    y = signal.resample_poly(x, 1, DEC)
    return np.clip(y / scale, -CLIP, CLIP).astype(np.float32), True


def raw64_patient(raw_dir, feat_dir, out_dir, sub):
    """Write out_dir/R64_{sub}.npy (float16, 3 x samples: eeg0, eeg1, ecg) and R64_{sub}.json (runs, flags)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import feats
    out = Path(out_dir)
    if (out / f"R64_{sub}.json").exists():
        return sub, "exists"
    A = pd.read_parquet(Path(feat_dir) / f"A_{sub}.parquet", columns=["run", "t"])
    n_by_run = A.groupby("run").size().sort_index()
    sos = _sos()
    parts, meta = [], []
    for run, n_sec in n_by_run.items():
        n = int(n_sec)
        seg = np.zeros((3, (n + PRE_S + POST_S) * FS_LO), np.float16)
        flags = {"eeg": False, "ecg": False}
        for mod in ("eeg", "ecg"):
            path = Path(raw_dir) / sub / f"{sub}_run-{int(run):02d}_{mod}.edf"
            if not path.exists():
                continue
            try:
                edf = feats.Edf(str(path))
                labs = [l for l in edf.labels if "annotation" not in l.lower()]
                if mod == "ecg":
                    labs = ([l for l in labs if "ECG" in l.upper()] or labs)[:1]
                else:
                    labs = labs[:2]
                for c, lab in enumerate(labs):
                    if abs(edf.fs(lab) - FS) > 1e-6:
                        continue
                    y, ok = _clean(edf.get(lab), sos[mod], EEG_SCALE if mod == "eeg" else ECG_SCALE)
                    m = min(len(y), n * FS_LO)
                    row = c if mod == "eeg" else 2
                    seg[row, PRE_S * FS_LO:PRE_S * FS_LO + m] = y[:m]
                    flags[mod] |= ok
                edf.close()
            except Exception as e:  # noqa: BLE001
                flags[f"{mod}_error"] = repr(e)
        parts.append(seg)
        meta.append(dict(run=int(run), n_sec=n, **flags))
    arr = np.concatenate(parts, 1) if parts else np.zeros((3, 0), np.float16)
    np.save(out / f"R64_{sub}.npy", arr)
    (out / f"R64_{sub}.json").write_text(json.dumps(meta), encoding="utf-8")
    return sub, f"{arr.shape[1] / FS_LO / 3600:.1f} h"


def _build_both(args):
    raw_dir, feat_dir, r64_dir, sub, exp, lib, need_feat = args
    sys.path.insert(0, lib)
    import feats  # noqa: WPS433
    t0 = time.perf_counter()
    logs = feats.build_patient(str(raw_dir), str(feat_dir), sub, exp) if need_feat else []
    import stage6_ssl as SS
    _, msg = SS.raw64_patient(raw_dir, feat_dir, r64_dir, sub)
    return sub, logs, msg, time.perf_counter() - t0


def fetch_build_ssl(subs, raw_dir, r64_dir, chunk_gb=10.0, workers=16, jobs=4, reuse=None):
    """As stage4_engine.fetch_and_build, plus the 64 Hz signal file from the same downloaded EDF files. Patients whose
    feature tables already exist (or are copied from `reuse`) only download their EEG and ECG files."""
    raw_dir, feat_dir, r64_dir = Path(raw_dir), Path(E.FEAT), Path(r64_dir)
    r64_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    if reuse:
        for s in subs:
            if not E.built(feat_dir, s) and all((Path(reuse) / f"{t}_{s}.parquet").exists() for t in "AB"):
                for t in "AB":
                    shutil.copy2(Path(reuse) / f"{t}_{s}.parquet", feat_dir / f"{t}_{s}.parquet")
    todo = [s for s in subs if not (E.built(feat_dir, s) and (r64_dir / f"R64_{s}.json").exists())]
    C.log(f"{len(subs)} patients, {len(todo)} to fetch")
    if not todo:
        return
    man = pd.read_csv(E.INDEX / "manifest.csv")
    man["sub"] = man["key"].str.split("/").str[1]
    man = man[man["key"].str.endswith(".edf") & man["sub"].isin(todo)]
    need_feat = {s: not E.built(feat_dir, s) for s in todo}
    man = man[[need_feat[s] or k.endswith(("_eeg.edf", "_ecg.edf")) for s, k in zip(man["sub"], man["key"])]]
    size = man.groupby("sub")["size"].sum().to_dict()
    chunks, cur, cur_b = [], [], 0
    for s in todo:
        if cur and cur_b + size.get(s, 0) > chunk_gb * 1e9:
            chunks.append(cur)
            cur, cur_b = [], 0
        cur.append(s)
        cur_b += size.get(s, 0)
    if cur:
        chunks.append(cur)
    ctx = multiprocessing.get_context("spawn")
    lib = str(Path(__file__).resolve().parent)
    for ci, ch in enumerate(chunks, 1):
        t0 = time.time()
        for s in ch:
            src = E.INDEX / "events" / s
            if src.is_dir():
                shutil.copytree(src, raw_dir / s, dirs_exist_ok=True)
        jobs_dl = list(man.loc[man["sub"].isin(ch), ["key", "size"]].itertuples(index=False, name=None))
        failed = []
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(E.fetch, k, int(n), raw_dir): k for k, n in jobs_dl}
            for f in as_completed(futs):
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    failed.append(f"{futs[f]}: {e}")
        C.log(f"chunk {ci}/{len(chunks)}: {len(ch)} patients downloaded in {time.time() - t0:.0f} s, {len(failed)} failed")
        with ProcessPoolExecutor(max(1, min(jobs, len(ch))), mp_context=ctx) as ex:
            futs = [ex.submit(_build_both, (str(raw_dir), str(feat_dir), str(r64_dir), s, E.expected_sizes(s), lib, need_feat[s]))
                    for s in ch]
            for f in as_completed(futs):
                try:
                    sub, logs, msg, sec = f.result()
                    if logs:
                        E._append_log(feat_dir, logs)
                    C.log(f"  built {sub}: raw64 {msg}, {sec:.0f} s")
                except Exception as e:  # noqa: BLE001
                    C.log("  BUILD FAILED", e)
        for s in ch:
            shutil.rmtree(raw_dir / s, ignore_errors=True)


# ============================================================================ windows
class Signals:
    """Memory-mapped 64 Hz signals of one patient and the window start of every feature row."""

    def __init__(self, r64_dir, sub):
        self.arr = np.load(Path(r64_dir) / f"R64_{sub}.npy", mmap_mode="r")
        meta = json.loads((Path(r64_dir) / f"R64_{sub}.json").read_text(encoding="utf-8"))
        j = np.concatenate([np.full(m["n_sec"], i) for i, m in enumerate(meta)]) if meta else np.zeros(0, int)
        self.n = int(sum(m["n_sec"] for m in meta))
        self.start = (np.arange(self.n) + (PRE_S + POST_S) * j) * FS_LO
        self.meta = meta

    def windows(self, rows):
        """(len(rows), 3, 640) float16 array of the windows of the given rows."""
        st = self.start[np.asarray(rows)]
        idx = st[:, None] + np.arange(WIN)[None, :]
        return np.ascontiguousarray(np.asarray(self.arr)[:, idx].transpose(1, 0, 2)) if len(st) else np.zeros((0, 3, WIN), np.float16)


def gather(r64_dir, rows_by_sub):
    X, owner = [], []
    for s, rows in rows_by_sub.items():
        if len(rows) == 0:
            continue
        sg = Signals(r64_dir, s)
        for i in range(0, len(rows), 20000):
            X.append(sg.windows(rows[i:i + 20000]))
        owner.append(np.full(len(rows), s))
    return (np.concatenate(X) if X else np.zeros((0, 3, WIN), np.float16)), (np.concatenate(owner) if owner else np.zeros(0))


def seizure_weights(rec):
    """Per-second training weights exactly as stage4_engine.prep: seizure seconds min(1, 60 s / duration), others 1."""
    w = np.ones(rec["n"], np.float32)
    for r, lo, hi in rec["runs"]:
        for _, z in rec["sz"][rec["sz"]["run"] == r].iterrows():
            w[lo + int(z["onset"]):min(lo + int(np.ceil(z["offset"])), hi)] = min(1.0, 60.0 / max(z["duration"], 1.0))
    return w


# ============================================================================ model
def build_model():
    import torch
    import torch.nn as nn

    class Enc(nn.Module):
        def __init__(self, cin):
            super().__init__()
            layers, c = [], cin
            for co, k in ((32, 7), (64, 7), (64, 7), (64, 5)):
                layers += [nn.Conv1d(c, co, k, stride=2, padding=k // 2), nn.BatchNorm1d(co), nn.GELU()]
                c = co
            self.conv = nn.Sequential(*layers)
            self.gru = nn.GRU(64, 64, batch_first=True)

        def forward(self, x):
            h = self.conv(x).transpose(1, 2)
            _, last = self.gru(h)
            return last[-1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.eeg, self.ecg = Enc(2), Enc(1)
            self.p_eeg, self.p_ecg = nn.Linear(64, 64), nn.Linear(64, 64)
            self.head = nn.Linear(128, 1)

        def embed(self, x):
            return self.eeg(x[:, :2]), self.ecg(x[:, 2:3])

        def forward(self, x):
            a, b = self.embed(x)
            return self.head(torch.cat([a, b], 1)).squeeze(1)

        def clip_loss(self, x, temp=0.1):
            a, b = self.embed(x)
            za = nn.functional.normalize(self.p_eeg(a), dim=1)
            zb = nn.functional.normalize(self.p_ecg(b), dim=1)
            lg = za @ zb.t() / temp
            t = torch.arange(len(x), device=x.device)
            return (nn.functional.cross_entropy(lg, t) + nn.functional.cross_entropy(lg.t(), t)) / 2

    return Net()


def _wrap(net, device):
    import torch
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        return torch.nn.DataParallel(net)
    return net


def _scaler(enabled):
    import torch
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def pretrain(net, Xu, device, steps, bs=512, lr=1e-3, seed=SEED):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    amp = device.type == "cuda"
    net.to(device).train()

    class Clip(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m.clip_loss(x).unsqueeze(0)
    model = _wrap(Clip(net), device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = _scaler(amp)
    hist = []
    for st in range(steps):
        idx = rng.integers(0, len(Xu), bs)
        x = torch.from_numpy(Xu[idx].astype(np.float32)).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = model(x).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sch.step()
        if st % 50 == 0:
            hist.append(float(loss.detach()))
    return hist


def supervise(net, X, y, w, device, epochs, mode, bs=512, lr=1e-3, seed=SEED):
    """mode 'scratch' / 'finetune': all weights trained (fine-tune: encoders at lr / 10); 'probe': head only."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    amp = device.type == "cuda"
    net.to(device).train()
    if mode == "probe":
        for p in list(net.eeg.parameters()) + list(net.ecg.parameters()):
            p.requires_grad_(False)
        net.eeg.eval(); net.ecg.eval()
        groups = [{"params": net.head.parameters(), "lr": lr}]
    elif mode == "finetune":
        groups = [{"params": list(net.eeg.parameters()) + list(net.ecg.parameters()), "lr": lr / 10},
                  {"params": net.head.parameters(), "lr": lr}]
    else:
        groups = [{"params": net.parameters(), "lr": lr}]
    model = _wrap(net, device)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    n_step = epochs * int(math.ceil(len(y) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=n_step)
    scaler = _scaler(amp)
    yt = torch.from_numpy(y.astype(np.float32))
    wt = torch.from_numpy(w.astype(np.float32))
    hist = []
    for ep in range(epochs):
        perm = rng.permutation(len(y))
        tot = 0.0
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            x = torch.from_numpy(X[idx].astype(np.float32)).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                lg = model(x)
            yy, ww = yt[idx].to(device), wt[idx].to(device)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lg.float(), yy, reduction="none") * ww).sum() / ww.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += float(loss.detach())
        hist.append(tot / max(1, math.ceil(len(y) / bs)))
    net.eval()
    return hist


def score_patient(net, r64_dir, sub, device, bs=4096):
    import torch
    sg = Signals(r64_dir, sub)
    out = np.empty(sg.n, np.float32)
    net.to(device).eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for i in range(0, sg.n, bs):
            x = torch.from_numpy(sg.windows(np.arange(i, min(i + bs, sg.n))).astype(np.float32)).to(device)
            out[i:i + bs] = torch.sigmoid(net(x).float()).cpu().numpy()
    return out


# ============================================================================ experiment
def run_ssl(subs_spec, out_dir, ev, r64_dir, pilot_folds=(0,), smoke=False):
    import torch
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if smoke else 2000
    info, subs = E.integrity(E.patient_set(subs_spec))
    subs = C.guard(subs)
    subs = [s for s in subs if (Path(r64_dir) / f"R64_{s}.json").exists()]
    fmap = C.fold_map(subs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R = dict(engine=ENGINE_SSL, env=C.env6(extra=("stage6_ssl.py",)), integrity=info, n_patients=len(subs), smoke=smoke,
             rules=RULES, pilot_folds=list(pilot_folds), device=str(device),
             n_gpu_used=(torch.cuda.device_count() if device.type == "cuda" else 0), results={}, errors={})
    with C.timer("sample"):
        S, REC = C.build_sample(subs, ev, cache_dir=None, keep_aux=False)
    fr = C.fold_rows(S, fmap)
    rng = np.random.default_rng(SEED + 91)
    tested = []
    cfg = dict(n_unlab=20000 if smoke else 200000, ssl_steps=100 if smoke else 3000, neg_frac=0.002 if smoke else 0.01,
               epochs=1 if smoke else 6)
    R["config"] = cfg
    for k in pilot_folds:
        train = [s for s in subs if fmap[s] != k]
        test = [s for s in subs if fmap[s] == k]
        tested += test
        C.log(f"fold {k}: {len(train)} training, {len(test)} held-out patients")
        # ---- LightGBM comparators on exactly the same training patients
        m = fr != k
        for d in ("all", "eeg"):
            with C.timer(f"lgb_{d}"):
                mdl = E.det_model(SEED).fit(S["X"][m][:, C.DETS[d]], S["y"][m], sample_weight=S["w"][m])
            for s in test:
                X = E.context(E.load(s))
                p = mdl.predict_proba(X[:, C.DETS[d]])[:, 1].astype(np.float32)
                p[REC[s]["impd"]] = 0.0
                REC[s][f"lgb_{d}"] = p
        # ---- unlabelled windows for pretraining (training patients only, impedance seconds excluded)
        per = max(1, cfg["n_unlab"] // len(train))
        rows_u = {}
        for s in train:
            ok = np.flatnonzero(~REC[s]["impd"])
            rows_u[s] = np.sort(rng.choice(ok, min(per, len(ok)), replace=False)) if len(ok) else ok
        with C.timer("gather_unlab"):
            Xu, _ = gather(r64_dir, rows_u)
        keep = (Xu[:, 2].astype(np.float32).std(1) > 0.01) & (Xu[:, :2].astype(np.float32).std(2).min(1) > 0.01)
        Xu = Xu[keep]                                   # CLIP needs both modalities present in the window
        # ---- labelled windows (training patients only)
        rows_l, ys, ws = {}, [], []
        for s in train:
            r = REC[s]
            pos = np.flatnonzero(r["szm"] & ~r["impd"])
            neg = np.flatnonzero(~r["near"] & ~r["impd"] & (rng.random(r["n"]) < cfg["neg_frac"]))
            rows = np.sort(np.concatenate([pos, neg]))
            rows_l[s] = rows
            ys.append(r["szm"][rows])
            ws.append(seizure_weights(r)[rows])
        with C.timer("gather_lab"):
            Xl, _ = gather(r64_dir, rows_l)
        yl, wl = np.concatenate(ys).astype(np.int8), np.concatenate(ws).astype(np.float32)
        C.log(f"fold {k}: {len(Xu)} unlabelled windows, {len(yl)} labelled ({int(yl.sum())} seizure seconds)")
        hist = {}
        with C.timer("ssl_pretrain"):
            base = build_model()
            hist["ssl"] = pretrain(base, Xu, device, cfg["ssl_steps"])
        sd = {kk: v.detach().cpu().clone() for kk, v in base.state_dict().items()}
        del Xu
        nets = {}
        for name, mode, init in (("A_scratch", "scratch", None), ("B_probe", "probe", sd), ("C_finetune", "finetune", sd)):
            net = build_model()
            if init is not None:
                net.load_state_dict(init)
            with C.timer(f"train_{name}"):
                hist[name] = supervise(net, Xl, yl, wl, device, cfg["epochs"], mode)
            nets[name] = net
            torch.save(net.state_dict(), out / f"s6_R2b_idea4_{name}_fold{k}.pt")
        del Xl
        t_inf, n_inf = 0.0, 0
        for s in test:
            for name, net in nets.items():
                t1 = time.perf_counter()
                p = score_patient(net, r64_dir, s, device)
                t_inf += time.perf_counter() - t1
                n_inf += len(p)
                n = REC[s]["n"]
                if len(p) != n:
                    raise RuntimeError(f"{s}: {len(p)} windows vs {n} feature rows")
                p[REC[s]["impd"]] = 0.0
                REC[s][name] = p
        R["results"][f"fold{k}_train"] = dict(hist=hist, n_train=len(train), n_test=len(test),
                                              inference_us_per_window=1e6 * t_inf / max(n_inf, 1))
        R["params"] = int(sum(p.numel() for p in nets["A_scratch"].parameters()))
        if device.type == "cuda":
            R["gpu_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    keys = ["A_scratch", "B_probe", "C_finetune", "lgb_all", "lgb_eeg"]
    pairs = [("C_finetune", "A_scratch"), ("B_probe", "A_scratch"), ("C_finetune", "lgb_all"), ("C_finetune", "lgb_eeg"),
             ("A_scratch", "lgb_eeg")]
    import stage6_r2 as R2
    with C.timer("eval"):
        R["results"]["eval"] = R2.eval_keys(REC, tested, keys, n_boot, pairs, SEED + 93)
    R["results"]["per_second_auc"] = R2.per_second_auc(REC, tested, keys)
    e = R["results"]["eval"]
    dCA, lb = e["diff"]["24.0"]["C_finetune-A_scratch"], (e["ci"]["24.0"].get("C_finetune-A_scratch") or [-1])[0]
    dCL, dCE = e["diff"]["24.0"]["C_finetune-lgb_all"], e["diff"]["24.0"]["C_finetune-lgb_eeg"]
    if dCA >= 0.05 and lb > 0 and dCL >= -0.02:
        dec = "GO"
    elif dCA >= 0.03 and dCE >= 0:
        dec = "CONDITIONAL GO"
    else:
        dec = "NO-GO"
    R["results"]["decision"] = dict(decision=dec, criteria=dict(C_minus_A=dCA, C_minus_A_lower=lb, C_minus_lgb_all=dCL,
                                                                C_minus_lgb_eeg=dCE, n_test_patients=len(tested)))
    R["timing_min"] = {kk: round(v / 60, 2) for kk, v in C.TIMES.items()}
    R["runtime_min"] = (time.time() - t0) / 60
    R["peak_rss_gb"] = C.peak_rss_gb()
    tag = "_smoke" if smoke else ""
    C.jdump(R, out / f"s6_R2b_results{tag}.json")
    write_report(R, out / f"s6_R2b_decisions{tag}.md")
    return R, REC


def write_report(R, path):
    tag = " (SMOKE RUN, not a result)" if R["smoke"] else ""
    r = R["results"]
    L = [f"# Stage 6, Researcher 2b: Idea 4 pilot (SSL raw-signal encoder){tag}", "",
         f"{ENGINE_SSL}. Pilot folds {R['pilot_folds']}, device {R['device']} ({R['n_gpu_used']} GPU used), "
         f"runtime {R['runtime_min']:.0f} min, peak RAM {R['peak_rss_gb']:.1f} GB, model parameters {R.get('params')}.", "",
         "Rules: " + " ".join(RULES["Idea 4"]), ""]
    if "decision" in r:
        dd = r["decision"]
        L += [f"**Decision: {dd['decision']}**  " + ", ".join(f"{k}={v if not isinstance(v, float) else round(v, 3)}" for k, v in dd["criteria"].items()), ""]
        e = r["eval"]
        L += [C.md_table(["Score"] + [f"Se @ {fa}/24h" for fa in LEVELS] + ["per-second AUROC"],
                         [[k] + [C.f3(e["sens"][str(fa)][k]) for fa in LEVELS] + [C.f3(r["per_second_auc"].get(k))]
                          for k in e["sens"]["24.0"]]), "",
              C.md_table(["Difference"] + [f"@ {fa}/24h (95 % CI)" for fa in LEVELS],
                         [[p] + [f"{e['diff'][str(fa)][p]:+.3f} ({C.fci(e['ci'][str(fa)].get(p))})" for fa in LEVELS]
                          for p in e["diff"]["24.0"]]), ""]
    for k, v in r.items():
        if k.endswith("_train"):
            L.append(f"- {k}: {v['n_train']} training / {v['n_test']} held-out patients, inference "
                     f"{v['inference_us_per_window']:.1f} us per window; last SSL loss "
                     f"{(v['hist'].get('ssl') or [float('nan')])[-1]:.3f}")
    if R["errors"]:
        L += ["", "## Errors", ""] + [f"- {k}: `{v.strip().splitlines()[-1]}`" for k, v in R["errors"].items()]
    L += ["", "Timing (min): " + ", ".join(f"{k} {v}" for k, v in R["timing_min"].items())]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
