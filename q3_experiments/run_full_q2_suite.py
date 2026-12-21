import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pycatch22
import scipy
import sklearn
import torch
from scipy.signal import welch
from scipy.special import softmax
from scipy.stats import chi2, kurtosis, skew, t, ttest_rel
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

sys.path.append(str(Path("minggu 1/vendor/code").resolve()))
from quant import Quant

OUT_DIR = Path("q3_experiments/results_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_ts(path):
    values, labels = [], []
    active = False
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not active:
                active = line.lower() == "@data"
                continue
            sig, lab = line.rsplit(":", 1)
            values.append([float(x) for x in sig.split(",")])
            labels.append(int(float(lab)))
    return np.array(values, dtype=np.float32), np.array(labels, dtype=np.int64)


def extract_welch_groups(X, nperseg=256):
    X = np.asarray(X, dtype=np.float64)
    noverlap = nperseg // 2
    eps = 1e-12
    absx = np.abs(X)
    peak = absx.max(axis=1)
    rms = np.sqrt(np.mean(X**2, axis=1))
    meanabs = absx.mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        temporal = np.column_stack([
            skew(X, axis=1, bias=False),
            kurtosis(X, axis=1, fisher=True, bias=False),
            peak / np.maximum(rms, eps),
            peak / np.maximum(meanabs, eps),
            rms / np.maximum(meanabs, eps),
            peak / np.maximum(np.mean(np.sqrt(absx), axis=1) ** 2, eps),
            np.mean(np.diff(np.signbit(X), axis=1), axis=1),
            np.sqrt(np.mean(np.diff(X, axis=1) ** 2, axis=1)),
        ])
    f, p = welch(
        X, fs=1.0, window="hann", nperseg=nperseg, noverlap=noverlap,
        nfft=nperseg, detrend="constant", axis=1, scaling="density",
    )
    total = p.sum(axis=1, keepdims=True)
    q = p / np.maximum(total, eps)
    freq = f / 0.5
    centroid = (q * freq).sum(axis=1)
    center = freq[None, :] - centroid[:, None]
    bw = np.sqrt((q * center**2).sum(axis=1))
    spec_skew = (q * center**3).sum(axis=1) / np.maximum(bw**3, eps)
    spec_kurt = (q * center**4).sum(axis=1) / np.maximum(bw**4, eps) - 3.0
    flat = np.exp(np.mean(np.log(np.maximum(p, eps)), axis=1)) / np.maximum(p.mean(axis=1), eps)
    ent = -(q * np.log(np.maximum(q, eps))).sum(axis=1) / np.log(len(f))
    roll = freq[np.argmax(np.cumsum(q, axis=1) >= 0.85, axis=1)]
    peakfreq = freq[np.argmax(p, axis=1)]
    spectral = np.column_stack([centroid, bw, spec_skew, spec_kurt, flat, ent, roll, peakfreq])
    edges = np.linspace(0, 0.5, 33)
    bands = np.column_stack([
        q[:, (f >= a) & ((f < b) if i < 31 else (f <= b))].sum(axis=1)
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))
    ])
    for arr in (temporal, spectral, bands):
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return temporal.astype(np.float32), spectral.astype(np.float32), bands.astype(np.float32)


def extract_welch48(X, nperseg=256):
    tf, sf, bf = extract_welch_groups(X, nperseg=nperseg)
    return np.column_stack([tf, sf, bf]).astype(np.float32)


def extract_catch22(X):
    feats = [pycatch22.catch22_all(row.tolist())["values"] for row in X]
    arr = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def extract_quant(X):
    xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    qm = Quant(depth=6, div=4)
    return qm.fit_transform(xt, None).numpy().astype(np.float32)


def make_et(max_features=0.1, seed=0):
    return ExtraTreesClassifier(
        n_estimators=200,
        criterion="entropy",
        max_features=max_features,
        bootstrap=False,
        random_state=seed,
        n_jobs=2,
    )


def make_ridge():
    return RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))


def eval_split(X_tr, y_tr, X_te, y_te, clf, is_ridge=False, multiclass=False):
    t0 = time.perf_counter()
    scaler = None
    if is_ridge:
        scaler = StandardScaler()
        X_tr_use = scaler.fit_transform(X_tr)
        X_te_use = scaler.transform(X_te)
    else:
        X_tr_use, X_te_use = X_tr, X_te

    clf.fit(X_tr_use, y_tr)
    fit_s = time.perf_counter() - t0
    y_pred = clf.predict(X_te_use)

    if multiclass:
        if is_ridge:
            dec = clf.decision_function(X_te_use)
            probs = softmax(dec, axis=1)
        else:
            probs = clf.predict_proba(X_te_use)
        auc = roc_auc_score(y_te, probs, multi_class="ovr", average="macro")
    else:
        if is_ridge:
            scores = clf.decision_function(X_te_use)
        else:
            scores = clf.predict_proba(X_te_use)[:, 1]
        auc = roc_auc_score(y_te, scores)

    return {
        "accuracy": float(accuracy_score(y_te, y_pred) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_te, y_pred) * 100.0),
        "macro_f1": float(f1_score(y_te, y_pred, average="macro") * 100.0),
        "roc_auc": float(auc),
        "fit_seconds": float(fit_s),
        "y_pred": y_pred,
        "alpha": float(clf.alpha_) if is_ridge else None,
        "model": clf,
        "scaler": scaler,
    }


def run_cv_splits(X_feat, y, splits, method_name, make_clf_fn, is_ridge=False, multiclass=False):
    oof_pred = np.empty_like(y)
    fold_rows = []
    for fid, (tr, te) in enumerate(splits):
        res = eval_split(X_feat[tr], y[tr], X_feat[te], y[te], make_clf_fn(), is_ridge=is_ridge, multiclass=multiclass)
        oof_pred[te] = res["y_pred"]
        fold_rows.append({
            "method": method_name,
            "fold": fid,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "accuracy": res["accuracy"],
            "balanced_accuracy": res["balanced_accuracy"],
            "macro_f1": res["macro_f1"],
            "roc_auc": res["roc_auc"],
            "fit_seconds": res["fit_seconds"],
            "alpha": res["alpha"],
        })
    df_f = pd.DataFrame(fold_rows)
    summary = {
        "method": method_name,
        "dim": int(X_feat.shape[1]),
        "n_folds": len(splits),
        "accuracy_mean": float(df_f["accuracy"].mean()),
        "accuracy_std": float(df_f["accuracy"].std(ddof=1)),
        "bal_acc_mean": float(df_f["balanced_accuracy"].mean()),
        "bal_acc_std": float(df_f["balanced_accuracy"].std(ddof=1)),
        "macro_f1_mean": float(df_f["macro_f1"].mean()),
        "macro_f1_std": float(df_f["macro_f1"].std(ddof=1)),
        "roc_auc_mean": float(df_f["roc_auc"].mean()),
        "roc_auc_std": float(df_f["roc_auc"].std(ddof=1)),
        "fit_mean": float(df_f["fit_seconds"].mean()),
        "fit_std": float(df_f["fit_seconds"].std(ddof=1)),
    }
    return df_f, summary, oof_pred


def holm_adjust(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_vals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def nadeau_bengio(deltas, n_train, n_test):
    k = len(deltas)
    mean_d = float(np.mean(deltas))
    var_d = float(np.var(deltas, ddof=1))
    corr_var = (1.0 / k + n_test / n_train) * var_d
    if corr_var <= 0.0:
        return 0.0, 1.0
    t_nb = mean_d / np.sqrt(corr_var)
    p_nb = 2.0 * (1.0 - t.cdf(abs(t_nb), df=k - 1))
    return float(t_nb), float(p_nb)


def mcnemar_test(y_true, pred_base, pred_comp):
    bc = pred_base == y_true
    cc = pred_comp == y_true
    b = int(np.sum(bc & ~cc))
    c = int(np.sum(~bc & cc))
    if b + c == 0:
        return 0, 0, 0.0, 1.0
    chi2_val = ((abs(b - c) - 1) ** 2) / (b + c)
    p_val = float(chi2.sf(chi2_val, df=1))
    return b, c, float(chi2_val), p_val


def paired_tests_block(df_folds, oofs, y_true, baseline_name, comparators, n_train, n_test, eval_tag):
    base_f1 = df_folds[df_folds["method"] == baseline_name].sort_values("fold")["macro_f1"].to_numpy()
    rows, raw_p = [], []
    for comp in comparators:
        cf1 = df_folds[df_folds["method"] == comp].sort_values("fold")["macro_f1"].to_numpy()
        delta = cf1 - base_f1
        t_stat, p_val = ttest_rel(cf1, base_f1)
        t_stat = float(t_stat) if np.isfinite(t_stat) else 0.0
        p_val = float(p_val) if np.isfinite(p_val) else 1.0
        t_nb, p_nb = nadeau_bengio(delta, n_train=n_train, n_test=n_test)
        b_cnt, c_cnt, mc_chi2, mc_p = mcnemar_test(y_true, oofs[baseline_name], oofs[comp])
        raw_p.append(p_val)
        rows.append({
            "evaluation": eval_tag,
            "baseline": baseline_name,
            "comparator": comp,
            "df": int(len(delta) - 1),
            "delta_pp": float(np.mean(delta)),
            "delta_sd_pp": float(np.std(delta, ddof=1)),
            "t_stat": t_stat,
            "p_raw": p_val,
            "t_nb": t_nb,
            "p_nb": p_nb,
            "mcnemar_b": b_cnt,
            "mcnemar_c": c_cnt,
            "mcnemar_chi2": mc_chi2,
            "mcnemar_p": mc_p,
        })
    p_holm = holm_adjust(raw_p)
    for r, ph in zip(rows, p_holm):
        r["p_holm"] = float(ph)
    return rows


def benchmark_batch_latency(X_sample, label):
    n = len(X_sample)
    res = {}
    for name, fn in [
        ("Welch48_n128", lambda x: extract_welch48(x, 128)),
        ("Welch48_n256", lambda x: extract_welch48(x, 256)),
        ("QUANT_4469D", extract_quant),
        ("Catch22_22D", extract_catch22),
    ]:
        _ = fn(X_sample[:10])
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = fn(X_sample)
            times.append(time.perf_counter() - t0)
        mean_t = float(np.mean(times))
        std_t = float(np.std(times))
        res[name] = {
            "dataset": label,
            "n_samples": int(n),
            "batch_total_s": mean_t,
            "batch_total_std_s": std_t,
            "per_sample_ms": (mean_t / n) * 1000.0,
            "throughput_sps": n / mean_t,
        }
    return res


def benchmark_streaming_latency(X_tr, y_tr, X_te, feat_fn, make_clf_fn, label, method_name, n_stream=200):
    F_tr = feat_fn(X_tr)
    clf = make_clf_fn()
    clf.fit(F_tr, y_tr)
    model_bytes = len(pickle.dumps(clf))

    subset = X_te[:n_stream]
    for i in range(5):
        f_w = feat_fn(subset[i : i + 1])
        _ = clf.predict(f_w)

    ext_ms, pred_ms = [], []
    for i in range(n_stream):
        row = subset[i : i + 1]
        t0 = time.perf_counter()
        f_row = feat_fn(row)
        t1 = time.perf_counter()
        _ = clf.predict(f_row)
        t2 = time.perf_counter()
        ext_ms.append((t1 - t0) * 1000.0)
        pred_ms.append((t2 - t1) * 1000.0)

    ext_mean = float(np.mean(ext_ms))
    pred_mean = float(np.mean(pred_ms))
    total_mean = ext_mean + pred_mean
    return {
        "dataset": label,
        "method": method_name,
        "n_stream": int(n_stream),
        "extract_ms_mean": ext_mean,
        "extract_ms_p95": float(np.percentile(ext_ms, 95)),
        "predict_ms_mean": pred_mean,
        "predict_ms_p95": float(np.percentile(pred_ms, 95)),
        "total_ms_mean": total_mean,
        "throughput_sps": 1000.0 / total_mean,
        "model_size_mb": model_bytes / (1024.0 * 1024.0),
    }


def main():
    env_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_model": "AMD Ryzen 7 8845HS",
        "cpu_count": os.cpu_count(),
        "threads_cap": 2,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "pycatch22": getattr(pycatch22, "__version__", "installed"),
    }
    (OUT_DIR / "environment_v2.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    print("Environment:", json.dumps(env_info))

    print("Loading FordA, FordB, CWRU-10...")
    Xa_tr, ya_tr = parse_ts("data/FordA_TRAIN.ts")
    Xa_te, ya_te = parse_ts("data/FordA_TEST.ts")
    Xa_all = np.vstack([Xa_tr, Xa_te])
    ya_all = np.concatenate([ya_tr, ya_te])

    Xb_tr, yb_tr = parse_ts("data/FordB_TRAIN.ts")
    Xb_te, yb_te = parse_ts("data/FordB_TEST.ts")
    Xb_all = np.vstack([Xb_tr, Xb_te])
    yb_all = np.concatenate([yb_tr, yb_te])

    cwru = np.load("data/cwru/cwru_10class_500.npz", allow_pickle=False)
    Xc_all = cwru["X"].astype(np.float32)
    yc_all = cwru["y"].astype(np.int64)
    loads_c = cwru["loads"].astype(np.int64)
    cwru_classes = [str(s) for s in cwru["class_names"]]

    datasets = {
        "FordA": (Xa_all, ya_all, len(Xa_tr), False, [-1, 1]),
        "FordB": (Xb_all, yb_all, len(Xb_tr), False, [-1, 1]),
        "CWRU10": (Xc_all, yc_all, None, True, list(range(10))),
    }

    print("Extracting features for all 3 datasets...")
    feats = {}
    for ds_name, (Xd, _, _, _, _) in datasets.items():
        t0 = time.perf_counter()
        fq = extract_quant(Xd)
        t_w256, s_w256, b_w256 = extract_welch_groups(Xd, nperseg=256)
        fw256 = np.column_stack([t_w256, s_w256, b_w256]).astype(np.float32)
        t_w128, s_w128, b_w128 = extract_welch_groups(Xd, nperseg=128)
        fw128 = np.column_stack([t_w128, s_w128, b_w128]).astype(np.float32)
        fc22 = extract_catch22(Xd)
        for name, arr in [("Q", fq), ("W256", fw256), ("W128", fw128), ("C22", fc22)]:
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in {ds_name} {name}")
        feats[ds_name] = {
            "QUANT": fq,
            "W256": fw256,
            "W128": fw128,
            "C22": fc22,
            "groups_256": (t_w256, s_w256, b_w256),
            "groups_128": (t_w128, s_w128, b_w128),
        }
        print(f"  {ds_name}: extracted in {time.perf_counter() - t0:.2f}s")

    method_specs = [
        ("QUANT_ET", "QUANT", lambda: make_et(0.1, 0), False),
        ("Welch48_Default_ET", "W256", lambda: make_et(0.1, 0), False),
        ("Welch48_Tuned_ET", "W128", lambda: make_et(0.5, 0), False),
        ("Catch22_ET", "C22", lambda: make_et(0.1, 0), False),
        ("Catch22_Tuned_ET", "C22", lambda: make_et(0.5, 0), False),
        ("QUANT_Ridge", "QUANT", make_ridge, True),
    ]
    comparators = ["Welch48_Default_ET", "Welch48_Tuned_ET", "Catch22_ET", "Catch22_Tuned_ET", "QUANT_Ridge"]

    print("1) Running M2 official splits (FordA, FordB)...")
    m2_rows = []
    for ds_name in ["FordA", "FordB"]:
        _, yd, n_tr, mc, _ = datasets[ds_name]
        for mname, fkey, clf_fn, is_r in method_specs:
            F = feats[ds_name][fkey]
            r = eval_split(F[:n_tr], yd[:n_tr], F[n_tr:], yd[n_tr:], clf_fn(), is_ridge=is_r, multiclass=mc)
            m2_rows.append({
                "dataset": ds_name,
                "method": mname,
                "dim": int(F.shape[1]),
                "accuracy": r["accuracy"],
                "balanced_accuracy": r["balanced_accuracy"],
                "macro_f1": r["macro_f1"],
                "roc_auc": r["roc_auc"],
                "fit_seconds": r["fit_seconds"],
                "alpha": r["alpha"],
            })
            print(f"  M2 {ds_name} {mname}: F1={r['macro_f1']:.2f}%, AUC={r['roc_auc']:.4f}, fit={r['fit_seconds']:.2f}s")
    pd.DataFrame(m2_rows).to_csv(OUT_DIR / "m2_official_splits.csv", index=False)

    print("2) Running 5-Fold Stratified CV (FordA, FordB, CWRU10) and LOLO 4-Fold (CWRU10)...")
    eval_configs = [
        ("FordA_5Fold", "FordA"),
        ("FordB_5Fold", "FordB"),
        ("CWRU10_5Fold", "CWRU10"),
        ("CWRU10_LOLO", "CWRU10"),
    ]
    all_folds, all_sums, all_tests = [], [], []
    oof_cms = {}
    oof_preds_store = {}

    for eval_tag, ds_name in eval_configs:
        _, yd, _, mc, labels = datasets[ds_name]
        if eval_tag == "CWRU10_LOLO":
            splits = [
                (np.where(loads_c != ld)[0], np.where(loads_c == ld)[0])
                for ld in range(4)
            ]
            n_tr_avg = 3000.0
            n_te_avg = 1000.0
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            splits = list(skf.split(np.zeros(len(yd)), yd))
            n_tr_avg = float(np.mean([len(tr) for tr, _ in splits]))
            n_te_avg = float(np.mean([len(te) for _, te in splits]))

        eval_folds, eval_oofs = [], {}
        for mname, fkey, clf_fn, is_r in method_specs:
            F = feats[ds_name][fkey]
            df_f, s, oof = run_cv_splits(F, yd, splits, mname, clf_fn, is_ridge=is_r, multiclass=mc)
            df_f.insert(0, "evaluation", eval_tag)
            s["evaluation"] = eval_tag
            s["dataset"] = ds_name
            eval_folds.append(df_f)
            all_folds.append(df_f)
            all_sums.append(s)
            eval_oofs[mname] = oof
            print(f"  {eval_tag} {mname}: F1={s['macro_f1_mean']:.2f} +/- {s['macro_f1_std']:.2f}%, AUC={s['roc_auc_mean']:.4f}, fit={s['fit_mean']:.2f}s")

        df_eval = pd.concat(eval_folds, ignore_index=True)
        tests = paired_tests_block(df_eval, eval_oofs, yd, "QUANT_ET", comparators, n_tr_avg, n_te_avg, eval_tag)
        all_tests.extend(tests)
        oof_cms[eval_tag] = {
            mname: confusion_matrix(yd, oof, labels=labels).tolist()
            for mname, oof in eval_oofs.items()
        }
        oof_preds_store[eval_tag] = {mname: oof.tolist() for mname, oof in eval_oofs.items()}

    df_all_folds = pd.concat(all_folds, ignore_index=True)
    df_all_sums = pd.DataFrame(all_sums)
    df_all_tests = pd.DataFrame(all_tests)
    df_all_folds.to_csv(OUT_DIR / "cv_all_folds.csv", index=False)
    df_all_sums.to_csv(OUT_DIR / "cv_all_summary.csv", index=False)
    df_all_tests.to_csv(OUT_DIR / "paired_tests_all.csv", index=False)
    (OUT_DIR / "oof_confusion_matrices.json").write_text(
        json.dumps({"cwru_classes": cwru_classes, "cms": oof_cms}, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "oof_predictions.json").write_text(
        json.dumps(oof_preds_store), encoding="utf-8"
    )

    print("3) Running Welch hyperparameter sensitivity (nperseg x max_features)...")
    sens_rows = []
    for eval_tag, ds_name in eval_configs:
        _, yd, _, mc, _ = datasets[ds_name]
        if eval_tag == "CWRU10_LOLO":
            splits = [
                (np.where(loads_c != ld)[0], np.where(loads_c == ld)[0])
                for ld in range(4)
            ]
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            splits = list(skf.split(np.zeros(len(yd)), yd))
        for nperseg in [128, 256]:
            Fw = feats[ds_name][f"W{nperseg}"]
            for mf in [0.1, "sqrt", 0.5]:
                _, s, _ = run_cv_splits(Fw, yd, splits, f"W{nperseg}_{mf}", lambda mf=mf: make_et(mf, 0), multiclass=mc)
                sens_rows.append({
                    "evaluation": eval_tag,
                    "dataset": ds_name,
                    "nperseg": int(nperseg),
                    "max_features": str(mf),
                    "bal_acc_mean": s["bal_acc_mean"],
                    "bal_acc_std": s["bal_acc_std"],
                    "macro_f1_mean": s["macro_f1_mean"],
                    "macro_f1_std": s["macro_f1_std"],
                    "roc_auc_mean": s["roc_auc_mean"],
                    "roc_auc_std": s["roc_auc_std"],
                    "fit_mean": s["fit_mean"],
                    "fit_std": s["fit_std"],
                })
                print(f"  Sens {eval_tag} ({nperseg}, {mf}): F1={s['macro_f1_mean']:.2f} +/- {s['macro_f1_std']:.2f}%")
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "welch_sensitivity_all.csv", index=False)

    for eval_tag in ["FordA_5Fold", "FordB_5Fold", "CWRU10_5Fold", "CWRU10_LOLO"]:
        d_main = df_all_sums[(df_all_sums["evaluation"] == eval_tag) & (df_all_sums["method"] == "Welch48_Default_ET")]["macro_f1_mean"].iloc[0]
        d_sens = df_sens[(df_sens["evaluation"] == eval_tag) & (df_sens["nperseg"] == 256) & (df_sens["max_features"] == "0.1")]["macro_f1_mean"].iloc[0]
        t_main = df_all_sums[(df_all_sums["evaluation"] == eval_tag) & (df_all_sums["method"] == "Welch48_Tuned_ET")]["macro_f1_mean"].iloc[0]
        t_sens = df_sens[(df_sens["evaluation"] == eval_tag) & (df_sens["nperseg"] == 128) & (df_sens["max_features"] == "0.5")]["macro_f1_mean"].iloc[0]
        assert abs(d_main - d_sens) < 1e-9, f"Mismatch default {eval_tag}: {d_main} vs {d_sens}"
        assert abs(t_main - t_sens) < 1e-9, f"Mismatch tuned {eval_tag}: {t_main} vs {t_sens}"
    print("  Verified 100% exact match between Main CV and Sensitivity grid.")

    print("4) Running Feature Group Ablation...")
    abl_rows = []
    for eval_tag, ds_name in [("FordA_5Fold", "FordA"), ("FordB_5Fold", "FordB"), ("CWRU10_5Fold", "CWRU10"), ("CWRU10_LOLO", "CWRU10")]:
        _, yd, _, mc, _ = datasets[ds_name]
        if eval_tag == "CWRU10_LOLO":
            splits = [
                (np.where(loads_c != ld)[0], np.where(loads_c == ld)[0])
                for ld in range(4)
            ]
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            splits = list(skf.split(np.zeros(len(yd)), yd))
        for nperseg, mf in [(256, 0.1), (128, 0.5)]:
            tf, sf, bf = feats[ds_name][f"groups_{nperseg}"]
            for gname, G in [
                ("Time_8D", tf),
                ("PSD_8D", sf),
                ("Bandpower_32D", bf),
                ("Spectral_40D", np.column_stack([sf, bf])),
                ("Full_48D", np.column_stack([tf, sf, bf])),
            ]:
                _, s, _ = run_cv_splits(G, yd, splits, gname, lambda mf=mf: make_et(mf, 0), multiclass=mc)
                abl_rows.append({
                    "evaluation": eval_tag,
                    "dataset": ds_name,
                    "nperseg": int(nperseg),
                    "max_features": str(mf),
                    "subset": gname,
                    "dim": int(G.shape[1]),
                    "macro_f1_mean": s["macro_f1_mean"],
                    "macro_f1_std": s["macro_f1_std"],
                    "bal_acc_mean": s["bal_acc_mean"],
                    "roc_auc_mean": s["roc_auc_mean"],
                })
                print(f"  Abl {eval_tag} ({nperseg},{mf}) {gname}: F1={s['macro_f1_mean']:.2f} +/- {s['macro_f1_std']:.2f}%")
    pd.DataFrame(abl_rows).to_csv(OUT_DIR / "ablation_all.csv", index=False)

    print("5) Running Impulse statistics check on FordA Welch48 OOF FN vs TP...")
    for key in ["Welch48_Default_ET", "Welch48_Tuned_ET"]:
        pred_a = np.array(oof_preds_store["FordA_5Fold"][key])
        fn_mask = (ya_all == 1) & (pred_a == -1)
        tp_mask = (ya_all == 1) & (pred_a == 1)
        tf_a = feats["FordA"]["groups_256"][0]
        # index 1 = excess kurtosis, index 2 = crest factor
        imp_stats = {
            "fn_count": int(fn_mask.sum()),
            "tp_count": int(tp_mask.sum()),
            "fn_kurt_mean": float(tf_a[fn_mask, 1].mean()),
            "fn_kurt_std": float(tf_a[fn_mask, 1].std(ddof=1)),
            "tp_kurt_mean": float(tf_a[tp_mask, 1].mean()),
            "tp_kurt_std": float(tf_a[tp_mask, 1].std(ddof=1)),
            "fn_crest_mean": float(tf_a[fn_mask, 2].mean()),
            "fn_crest_std": float(tf_a[fn_mask, 2].std(ddof=1)),
            "tp_crest_mean": float(tf_a[tp_mask, 2].mean()),
            "tp_crest_std": float(tf_a[tp_mask, 2].std(ddof=1)),
        }
        if key == "Welch48_Default_ET":
            forda_imp = {key: imp_stats}
        else:
            forda_imp[key] = imp_stats
    (OUT_DIR / "forda_fn_impulse_stats.json").write_text(json.dumps(forda_imp, indent=2), encoding="utf-8")

    print("6) Running End-to-End Batch & Streaming Latency Benchmarks...")
    batch_lat = {
        "FordA": benchmark_batch_latency(Xa_te, "FordA"),
        "FordB": benchmark_batch_latency(Xb_te, "FordB"),
        "CWRU10": benchmark_batch_latency(Xc_all[loads_c == 3], "CWRU10"),
    }
    tr_c_idx = loads_c != 3
    te_c_idx = loads_c == 3
    stream_lat = [
        benchmark_streaming_latency(Xa_tr, ya_tr, Xa_te, lambda x: extract_welch48(x, 128), lambda: make_et(0.5, 0), "FordA", "Welch48_Tuned_ET"),
        benchmark_streaming_latency(Xa_tr, ya_tr, Xa_te, lambda x: extract_welch48(x, 256), lambda: make_et(0.1, 0), "FordA", "Welch48_Default_ET"),
        benchmark_streaming_latency(Xa_tr, ya_tr, Xa_te, extract_quant, lambda: make_et(0.1, 0), "FordA", "QUANT_ET"),
        benchmark_streaming_latency(Xa_tr, ya_tr, Xa_te, extract_catch22, lambda: make_et(0.1, 0), "FordA", "Catch22_ET"),
        benchmark_streaming_latency(Xa_tr, ya_tr, Xa_te, extract_catch22, lambda: make_et(0.5, 0), "FordA", "Catch22_Tuned_ET"),
        benchmark_streaming_latency(Xc_all[tr_c_idx], yc_all[tr_c_idx], Xc_all[te_c_idx], lambda x: extract_welch48(x, 128), lambda: make_et(0.5, 0), "CWRU10", "Welch48_Tuned_ET"),
        benchmark_streaming_latency(Xc_all[tr_c_idx], yc_all[tr_c_idx], Xc_all[te_c_idx], lambda x: extract_welch48(x, 256), lambda: make_et(0.1, 0), "CWRU10", "Welch48_Default_ET"),
        benchmark_streaming_latency(Xc_all[tr_c_idx], yc_all[tr_c_idx], Xc_all[te_c_idx], extract_quant, lambda: make_et(0.1, 0), "CWRU10", "QUANT_ET"),
        benchmark_streaming_latency(Xc_all[tr_c_idx], yc_all[tr_c_idx], Xc_all[te_c_idx], extract_catch22, lambda: make_et(0.1, 0), "CWRU10", "Catch22_ET"),
        benchmark_streaming_latency(Xc_all[tr_c_idx], yc_all[tr_c_idx], Xc_all[te_c_idx], extract_catch22, lambda: make_et(0.5, 0), "CWRU10", "Catch22_Tuned_ET"),
    ]
    (OUT_DIR / "latency_v2.json").write_text(
        json.dumps({"batch": batch_lat, "streaming": stream_lat}, indent=2), encoding="utf-8"
    )
    print("Done. All v2 results saved to", OUT_DIR)


if __name__ == "__main__":
    main()
