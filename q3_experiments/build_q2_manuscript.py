import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RES_DIR = Path("q3_experiments/results_v2")
OUT_DIR = Path("overleaf_q3_en")
ZIP_PATH = Path("overleaf_q2_q3_en_siap_upload.zip")


def fmt_p_tex(p):
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"${mant:.1f}\!\times\!10^{{{exp}}}$"
    if p < 0.001:
        return f"${p:.4f}$"
    return f"${p:.3f}$"


def load_data():
    env = json.loads((RES_DIR / "environment_v2.json").read_text(encoding="utf-8"))
    m2 = pd.read_csv(RES_DIR / "m2_official_splits.csv")
    cv = pd.read_csv(RES_DIR / "cv_all_summary.csv")
    tests = pd.read_csv(RES_DIR / "paired_tests_all.csv")
    sens = pd.read_csv(RES_DIR / "welch_sensitivity_all.csv", dtype={"max_features": str})
    abl = pd.read_csv(RES_DIR / "ablation_all.csv", dtype={"max_features": str})
    lat = json.loads((RES_DIR / "latency_v2.json").read_text(encoding="utf-8"))
    cms = json.loads((RES_DIR / "oof_confusion_matrices.json").read_text(encoding="utf-8"))
    imp = json.loads((RES_DIR / "forda_fn_impulse_stats.json").read_text(encoding="utf-8"))
    return env, m2, cv, tests, sens, abl, lat, cms, imp


def gcv(cv, ev, m):
    return cv[(cv["evaluation"] == ev) & (cv["method"] == m)].iloc[0]


def gm2(m2, ds, m):
    return m2[(m2["dataset"] == ds) & (m2["method"] == m)].iloc[0]


def gt(tests, ev, comp):
    return tests[(tests["evaluation"] == ev) & (tests["comparator"] == comp)].iloc[0]


def gsens(sens, ev, nperseg, mf):
    return sens[(sens["evaluation"] == ev) & (sens["nperseg"] == nperseg) & (sens["max_features"] == str(mf))].iloc[0]


def gabl(abl, ev, nperseg, mf, sub):
    return abl[(abl["evaluation"] == ev) & (abl["nperseg"] == nperseg) & (abl["max_features"] == str(mf)) & (abl["subset"] == sub)].iloc[0]


def gstream(lat, ds, m):
    return [s for s in lat["streaming"] if s["dataset"] == ds and s["method"] == m][0]


def build_latex():
    env, m2, cv, tests, sens, abl, lat, cms, imp = load_data()

    m_short = {
        "QUANT_ET": "QUANT+ET",
        "Welch48_Default_ET": "Welch48 (256, 0.1)",
        "Welch48_Tuned_ET": "Welch48 (128, 0.5)",
        "Catch22_ET": "Catch22 (0.1)",
        "Catch22_Tuned_ET": "Catch22 (0.5)",
        "QUANT_Ridge": "QUANT+Ridge",
    }
    m_full = {
        "QUANT_ET": "QUANT + ExtraTrees",
        "Welch48_Default_ET": "Welch48 Default (256, 0.1)",
        "Welch48_Tuned_ET": "Welch48 Tuned (128, 0.5)",
        "Catch22_ET": "Catch22 Default (0.1)",
        "Catch22_Tuned_ET": "Catch22 Tuned (0.5)",
        "QUANT_Ridge": "QUANT + Ridge",
    }
    m_order = [
        "QUANT_ET",
        "Welch48_Default_ET",
        "Welch48_Tuned_ET",
        "Catch22_ET",
        "Catch22_Tuned_ET",
        "QUANT_Ridge",
    ]
    comp_order = [
        "Welch48_Default_ET",
        "Welch48_Tuned_ET",
        "Catch22_ET",
        "Catch22_Tuned_ET",
        "QUANT_Ridge",
    ]

    # Table III (single-col): M2 official splits
    m2_rows = []
    for ds_i, ds in enumerate(["FordA", "FordB"]):
        split_lbl = "3,601 train / 1,320 test" if ds == "FordA" else "3,636 train / 810 test"
        if ds_i > 0:
            m2_rows.append("\\addlinespace[2pt]")
        m2_rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{ds} ({split_lbl})}}}} \\")
        best_acc = m2[m2["dataset"] == ds]["accuracy"].max()
        best_f1 = m2[m2["dataset"] == ds]["macro_f1"].max()
        best_auc = m2[m2["dataset"] == ds]["roc_auc"].max()
        best_fit = m2[m2["dataset"] == ds]["fit_seconds"].min()
        for m in m_order:
            r = gm2(m2, ds, m)
            acc_s = f"\\textbf{{{r['accuracy']:.2f}}}" if abs(r["accuracy"] - best_acc) < 1e-6 else f"{r['accuracy']:.2f}"
            f1_s = f"\\textbf{{{r['macro_f1']:.2f}}}" if abs(r["macro_f1"] - best_f1) < 1e-6 else f"{r['macro_f1']:.2f}"
            auc_s = f"\\textbf{{{r['roc_auc']:.4f}}}" if abs(r["roc_auc"] - best_auc) < 1e-6 else f"{r['roc_auc']:.4f}"
            fit_s = f"\\textbf{{{r['fit_seconds']:.2f}}}" if abs(r["fit_seconds"] - best_fit) < 1e-6 else f"{r['fit_seconds']:.2f}"
            m2_rows.append(f"{m_short[m]} & {acc_s} & {f1_s} & {auc_s} & {fit_s} \\\\")
        if ds_i == 0:
            m2_rows.append("\\midrule")
    m2_tex = "\n".join(m2_rows)

    # Table IV (double-col): Unified CV summary
    ev_meta = [
        ("FordA_5Fold", "FordA (5-Fold)"),
        ("FordB_5Fold", "FordB (5-Fold)"),
        ("CWRU10_5Fold", "CWRU-10 (5-Fold)"),
        ("CWRU10_LOLO", "CWRU-10 (LOLO)"),
    ]
    cv_rows = []
    for ei, (ev, ev_lbl) in enumerate(ev_meta):
        best_bal = cv[cv["evaluation"] == ev]["bal_acc_mean"].max()
        best_f1 = cv[cv["evaluation"] == ev]["macro_f1_mean"].max()
        best_auc = cv[cv["evaluation"] == ev]["roc_auc_mean"].max()
        best_fit = cv[cv["evaluation"] == ev]["fit_mean"].min()
        for mi, m in enumerate(m_order):
            r = gcv(cv, ev, m)
            ev_col = ev_lbl if mi == 0 else ""
            bal_s = f"$\\mathbf{{{r['bal_acc_mean']:.2f} \\pm {r['bal_acc_std']:.2f}}}$" if abs(r["bal_acc_mean"] - best_bal) < 1e-6 else f"${r['bal_acc_mean']:.2f} \\pm {r['bal_acc_std']:.2f}$"
            f1_s = f"$\\mathbf{{{r['macro_f1_mean']:.2f} \\pm {r['macro_f1_std']:.2f}}}$" if abs(r["macro_f1_mean"] - best_f1) < 1e-6 else f"${r['macro_f1_mean']:.2f} \\pm {r['macro_f1_std']:.2f}$"
            auc_s = f"$\\mathbf{{{r['roc_auc_mean']:.4f}}}$" if abs(r["roc_auc_mean"] - best_auc) < 1e-6 else f"${r['roc_auc_mean']:.4f}$"
            fit_s = f"\\textbf{{{r['fit_mean']:.2f}}}" if abs(r["fit_mean"] - best_fit) < 1e-6 else f"{r['fit_mean']:.2f}"
            cv_rows.append(f"{ev_col} & {m_full[m]} & {bal_s} & {f1_s} & {auc_s} & {fit_s} \\\\")
        if ei < len(ev_meta) - 1:
            cv_rows.append("\\midrule")
    cv_tex = "\n".join(cv_rows)

    # Table V (double-col): Paired tests (5 comparators, Holm-adjusted)
    comp_short = {
        "Welch48_Default_ET": "Welch48 Def.",
        "Welch48_Tuned_ET": "Welch48 Tuned",
        "Catch22_ET": "Catch22 (0.1)",
        "Catch22_Tuned_ET": "Catch22 (0.5)",
        "QUANT_Ridge": "QUANT+Ridge",
    }
    test_rows = []
    for ei, (ev, ev_lbl) in enumerate(ev_meta):
        for ci, comp in enumerate(comp_order):
            r = gt(tests, ev, comp)
            ev_col = ev_lbl if ci == 0 else ""
            sgn = "+" if r["delta_pp"] >= 0 else ""
            p_h = f"\\textbf{{{fmt_p_tex(r['p_holm'])}}}" if r["p_holm"] < 0.05 else fmt_p_tex(r["p_holm"])
            p_m = f"\\textbf{{{fmt_p_tex(r['mcnemar_p'])}}}" if r["mcnemar_p"] < 0.05 else fmt_p_tex(r["mcnemar_p"])
            test_rows.append(
                f"{ev_col} & {comp_short[comp]} & ${sgn}{r['delta_pp']:.2f}$ & ${r['t_stat']:.2f}$ ({int(r['df'])}) & "
                f"{p_h} & ${r['t_nb']:.2f}$ ({fmt_p_tex(r['p_nb'])}) & {int(r['mcnemar_b'])}/{int(r['mcnemar_c'])} & {p_m} \\\\"
            )
        if ei < len(ev_meta) - 1:
            test_rows.append("\\midrule")
    test_tex = "\n".join(test_rows)

    # Table VI (single-col): Welch sensitivity 2x3 grid
    sens_rows = []
    for np_i, nperseg in enumerate([256, 128]):
        for mf in ["0.1", "sqrt", "0.5"]:
            cells = []
            for ev, _ in ev_meta:
                r = gsens(sens, ev, nperseg, mf)
                best_ev = sens[sens["evaluation"] == ev]["macro_f1_mean"].max()
                val = f"${r['macro_f1_mean']:.2f}\\pm{r['macro_f1_std']:.2f}$"
                if abs(r["macro_f1_mean"] - best_ev) < 1e-6:
                    val = f"$\\mathbf{{{r['macro_f1_mean']:.2f}\\pm{r['macro_f1_std']:.2f}}}$"
                cells.append(val)
            sens_rows.append(f"{nperseg}, {mf} & " + " & ".join(cells) + " \\\\")
        if np_i == 0:
            sens_rows.append("\\midrule")
    sens_tex = "\n".join(sens_rows)

    # Table VII (single-col): Batch latency
    batch = lat["batch"]
    ext_specs = [
        ("Welch48_n128", "Welch48 ($N_s$=128)"),
        ("Welch48_n256", "Welch48 ($N_s$=256)"),
        ("QUANT_4469D", "QUANT (4,469D)"),
        ("Catch22_22D", "Catch22 (22D)"),
    ]
    lat_rows = []
    for key, lbl in ext_specs:
        fa, fb, cw = batch["FordA"][key], batch["FordB"][key], batch["CWRU10"][key]
        sps = [batch[d]["QUANT_4469D"]["per_sample_ms"] / batch[d][key]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]
        sp_str = "$1.0\\times$" if key == "QUANT_4469D" else f"{min(sps):.1f}--{max(sps):.1f}$\\times$"
        lat_rows.append(f"{lbl} & {fa['per_sample_ms']:.3f} & {fb['per_sample_ms']:.3f} & {cw['per_sample_ms']:.3f} & {sp_str} \\\\")
    lat_tex = "\n".join(lat_rows)

    # Table VIII (single-col): Single-sample streaming latency
    stream_rows = []
    for si, ds in enumerate(["FordA", "CWRU10"]):
        ds_lbl = "FordA" if ds == "FordA" else "CWRU-10"
        if si > 0:
            stream_rows.append("\\addlinespace[2pt]")
        stream_rows.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{ds_lbl}}}}} \\")
        items = [s for s in lat["streaming"] if s["dataset"] == ds]
        for s in items:
            stream_rows.append(
                f"{m_short[s['method']]} & {s['extract_ms_mean']:.2f} & {s['predict_ms_mean']:.2f} & "
                f"{s['total_ms_mean']:.2f} & {s['throughput_sps']:.1f} & {s['model_size_mb']:.2f} \\\\"
            )
        if si == 0:
            stream_rows.append("\\midrule")
    stream_tex = "\n".join(stream_rows)

    # Table IX (single-col): Ablation
    abl_subsets = [
        ("Time_8D", "Time (8D)"),
        ("PSD_8D", "PSD stats (8D)"),
        ("Bandpower_32D", "Bands (32D)"),
        ("Spectral_40D", "Spectral (40D)"),
        ("Full_48D", "Full (48D)"),
    ]
    abl_rows = []
    for ci, (npg, mf, hdr) in enumerate([(256, "0.1", "Default ($N_s=256$, subsampling $0.1$)"), (128, "0.5", "Tuned ($N_s=128$, subsampling $0.5$)")]):
        if ci > 0:
            abl_rows.append("\\addlinespace[2pt]")
        abl_rows.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{hdr}}}}} \\")
        for skey, slbl in abl_subsets:
            cells = []
            for ev in ["FordA_5Fold", "FordB_5Fold", "CWRU10_LOLO"]:
                r = gabl(abl, ev, npg, mf, skey)
                cells.append(f"${r['macro_f1_mean']:.2f}\\pm{r['macro_f1_std']:.2f}$")
            abl_rows.append(f"{slbl} & " + " & ".join(cells) + " \\\\")
        if ci == 0:
            abl_rows.append("\\midrule")
    abl_tex = "\n".join(abl_rows)

    # Dynamic stats for prose
    fa_q = gcv(cv, "FordA_5Fold", "QUANT_ET")
    fa_wd = gcv(cv, "FordA_5Fold", "Welch48_Default_ET")
    fa_wt = gcv(cv, "FordA_5Fold", "Welch48_Tuned_ET")
    fa_c22d = gcv(cv, "FordA_5Fold", "Catch22_ET")
    fa_c22t = gcv(cv, "FordA_5Fold", "Catch22_Tuned_ET")
    fb_q = gcv(cv, "FordB_5Fold", "QUANT_ET")
    fb_wd = gcv(cv, "FordB_5Fold", "Welch48_Default_ET")
    fb_wt = gcv(cv, "FordB_5Fold", "Welch48_Tuned_ET")
    fb_c22d = gcv(cv, "FordB_5Fold", "Catch22_ET")
    fb_c22t = gcv(cv, "FordB_5Fold", "Catch22_Tuned_ET")
    cw5_wt = gcv(cv, "CWRU10_5Fold", "Welch48_Tuned_ET")
    cw5_c22t = gcv(cv, "CWRU10_5Fold", "Catch22_Tuned_ET")
    cw5_r = gcv(cv, "CWRU10_5Fold", "QUANT_Ridge")
    cwl_q = gcv(cv, "CWRU10_LOLO", "QUANT_ET")
    cwl_wd = gcv(cv, "CWRU10_LOLO", "Welch48_Default_ET")
    cwl_wt = gcv(cv, "CWRU10_LOLO", "Welch48_Tuned_ET")
    cwl_c22d = gcv(cv, "CWRU10_LOLO", "Catch22_ET")
    cwl_c22t = gcv(cv, "CWRU10_LOLO", "Catch22_Tuned_ET")
    cwl_r = gcv(cv, "CWRU10_LOLO", "QUANT_Ridge")
    cwl_best_sens = gsens(sens, "CWRU10_LOLO", 128, "sqrt")

    m2_fa_q = gm2(m2, "FordA", "QUANT_ET")
    m2_fa_wt = gm2(m2, "FordA", "Welch48_Tuned_ET")
    m2_fa_c22t = gm2(m2, "FordA", "Catch22_Tuned_ET")
    m2_fb_q = gm2(m2, "FordB", "QUANT_ET")
    m2_fb_wt = gm2(m2, "FordB", "Welch48_Tuned_ET")
    m2_fb_c22 = gm2(m2, "FordB", "Catch22_ET")
    m2_fb_c22t = gm2(m2, "FordB", "Catch22_Tuned_ET")

    t_fa_def = gt(tests, "FordA_5Fold", "Welch48_Default_ET")
    t_fa_tun = gt(tests, "FordA_5Fold", "Welch48_Tuned_ET")
    t_fa_c22 = gt(tests, "FordA_5Fold", "Catch22_ET")
    t_fa_c22t = gt(tests, "FordA_5Fold", "Catch22_Tuned_ET")
    t_fb_def = gt(tests, "FordB_5Fold", "Welch48_Default_ET")
    t_fb_tun = gt(tests, "FordB_5Fold", "Welch48_Tuned_ET")
    t_fb_c22 = gt(tests, "FordB_5Fold", "Catch22_ET")
    t_fb_c22t = gt(tests, "FordB_5Fold", "Catch22_Tuned_ET")
    t_cw5_c22 = gt(tests, "CWRU10_5Fold", "Catch22_ET")
    t_cw5_c22t = gt(tests, "CWRU10_5Fold", "Catch22_Tuned_ET")
    t_cwl_tun = gt(tests, "CWRU10_LOLO", "Welch48_Tuned_ET")
    t_cwl_def = gt(tests, "CWRU10_LOLO", "Welch48_Default_ET")
    t_cwl_c22t = gt(tests, "CWRU10_LOLO", "Catch22_Tuned_ET")

    imp_t = imp["Welch48_Tuned_ET"]
    fa_cm_q = cms["cms"]["FordA_5Fold"]["QUANT_ET"]
    fa_cm_wd = cms["cms"]["FordA_5Fold"]["Welch48_Default_ET"]
    fa_cm_wt = cms["cms"]["FordA_5Fold"]["Welch48_Tuned_ET"]
    fb_cm_q = cms["cms"]["FordB_5Fold"]["QUANT_ET"]
    fb_cm_wt = cms["cms"]["FordB_5Fold"]["Welch48_Tuned_ET"]

    cwl_err_q = int(np.array(cms["cms"]["CWRU10_LOLO"]["QUANT_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["QUANT_ET"]))
    cwl_err_wt = int(np.array(cms["cms"]["CWRU10_LOLO"]["Welch48_Tuned_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["Welch48_Tuned_ET"]))
    cwl_err_c22 = int(np.array(cms["cms"]["CWRU10_LOLO"]["Catch22_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["Catch22_ET"]))
    cwl_err_c22t = int(np.array(cms["cms"]["CWRU10_LOLO"]["Catch22_Tuned_ET"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["Catch22_Tuned_ET"]))
    cwl_err_r = int(np.array(cms["cms"]["CWRU10_LOLO"]["QUANT_Ridge"]).sum() - np.trace(cms["cms"]["CWRU10_LOLO"]["QUANT_Ridge"]))
    cw5_err_wt = int(np.array(cms["cms"]["CWRU10_5Fold"]["Welch48_Tuned_ET"]).sum() - np.trace(cms["cms"]["CWRU10_5Fold"]["Welch48_Tuned_ET"]))

    # Fit speedups for Welch48 Tuned vs QUANT+ET
    fit_ratios = [
        gcv(cv, ev, "QUANT_ET")["fit_mean"] / gcv(cv, ev, "Welch48_Tuned_ET")["fit_mean"]
        for ev, _ in ev_meta
    ]
    fit_sp_min, fit_sp_max = min(fit_ratios), max(fit_ratios)
    fit_wt_vals = [gcv(cv, ev, "Welch48_Tuned_ET")["fit_mean"] for ev, _ in ev_meta]
    fit_q_vals = [gcv(cv, ev, "QUANT_ET")["fit_mean"] for ev, _ in ev_meta]
    m2_fa_fit_sp = m2_fa_q["fit_seconds"] / m2_fa_wt["fit_seconds"]

    # Batch latency ratios (Welch48 n128 vs QUANT and vs Catch22)
    b_w128_ms = [batch[d]["Welch48_n128"]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]
    b_w128_sps = [batch[d]["Welch48_n128"]["throughput_sps"] for d in ["FordA", "FordB", "CWRU10"]]
    b_q_ratios = [batch[d]["QUANT_4469D"]["per_sample_ms"] / batch[d]["Welch48_n128"]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]
    b_c_ratios = [batch[d]["Catch22_22D"]["per_sample_ms"] / batch[d]["Welch48_n128"]["per_sample_ms"] for d in ["FordA", "FordB", "CWRU10"]]

    # Streaming latency stats
    st_fa_wt = gstream(lat, "FordA", "Welch48_Tuned_ET")
    st_fa_wd = gstream(lat, "FordA", "Welch48_Default_ET")
    st_fa_q = gstream(lat, "FordA", "QUANT_ET")
    st_fa_c22 = gstream(lat, "FordA", "Catch22_ET")
    st_fa_c22t = gstream(lat, "FordA", "Catch22_Tuned_ET")
    st_cw_wt = gstream(lat, "CWRU10", "Welch48_Tuned_ET")
    st_cw_wd = gstream(lat, "CWRU10", "Welch48_Default_ET")
    st_cw_q = gstream(lat, "CWRU10", "QUANT_ET")
    st_cw_c22 = gstream(lat, "CWRU10", "Catch22_ET")
    st_cw_c22t = gstream(lat, "CWRU10", "Catch22_Tuned_ET")

    st_ext_w_min = min(st_fa_wt["extract_ms_mean"], st_fa_wd["extract_ms_mean"], st_cw_wt["extract_ms_mean"], st_cw_wd["extract_ms_mean"])
    st_ext_w_max = max(st_fa_wt["extract_ms_mean"], st_fa_wd["extract_ms_mean"], st_cw_wt["extract_ms_mean"], st_cw_wd["extract_ms_mean"])
    st_ext_q_min = min(st_fa_q["extract_ms_mean"], st_cw_q["extract_ms_mean"])
    st_ext_q_max = max(st_fa_q["extract_ms_mean"], st_cw_q["extract_ms_mean"])
    st_ext_sp = (st_fa_q["extract_ms_mean"] / st_fa_wt["extract_ms_mean"] + st_cw_q["extract_ms_mean"] / st_cw_wt["extract_ms_mean"]) / 2.0
    st_tot_q_min = min(st_fa_q["total_ms_mean"], st_cw_q["total_ms_mean"])
    st_tot_q_max = max(st_fa_q["total_ms_mean"], st_cw_q["total_ms_mean"])
    st_tot_w_min = min(st_fa_wt["total_ms_mean"], st_fa_wd["total_ms_mean"], st_cw_wt["total_ms_mean"], st_cw_wd["total_ms_mean"])
    st_tot_w_max = max(st_fa_wt["total_ms_mean"], st_fa_wd["total_ms_mean"], st_cw_wt["total_ms_mean"], st_cw_wd["total_ms_mean"])
    st_mb_w_min = min(st_fa_wt["model_size_mb"], st_cw_wt["model_size_mb"])
    st_mb_w_max = max(st_fa_wt["model_size_mb"], st_cw_wt["model_size_mb"])
    mb_red_fa = st_fa_wd["model_size_mb"] / st_fa_wt["model_size_mb"]
    mb_red_cw = st_cw_wd["model_size_mb"] / st_cw_wt["model_size_mb"]

    # Sensitivity gains (128 vs 256)
    ab_deltas = [
        gsens(sens, ev, 128, mf)["macro_f1_mean"] - gsens(sens, ev, 256, mf)["macro_f1_mean"]
        for ev in ["FordA_5Fold", "FordB_5Fold"]
        for mf in ["0.1", "sqrt", "0.5"]
    ]
    cwl_deltas = [
        gsens(sens, "CWRU10_LOLO", 128, mf)["macro_f1_mean"] - gsens(sens, "CWRU10_LOLO", 256, mf)["macro_f1_mean"]
        for mf in ["0.1", "sqrt", "0.5"]
    ]

    # Ablation deltas (Full vs Spectral)
    fa_abl_d = [
        gabl(abl, "FordA_5Fold", npg, mf, "Full_48D")["macro_f1_mean"] - gabl(abl, "FordA_5Fold", npg, mf, "Spectral_40D")["macro_f1_mean"]
        for npg, mf in [(256, "0.1"), (128, "0.5")]
    ]
    fb_abl_d = [
        gabl(abl, "FordB_5Fold", npg, mf, "Full_48D")["macro_f1_mean"] - gabl(abl, "FordB_5Fold", npg, mf, "Spectral_40D")["macro_f1_mean"]
        for npg, mf in [(256, "0.1"), (128, "0.5")]
    ]

    max_catch_5f_p = max(t_fa_c22["p_holm"], t_fb_c22["p_holm"], t_cw5_c22["p_holm"], t_fa_c22t["p_holm"], t_fb_c22t["p_holm"], t_cw5_c22t["p_holm"])

    tex = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{tabularx}}
\usepackage{{stfloats}}
\usepackage{{microtype}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{url}}

\renewcommand{{\topfraction}}{{0.92}}
\renewcommand{{\bottomfraction}}{{0.85}}
\renewcommand{{\textfraction}}{{0.06}}
\renewcommand{{\floatpagefraction}}{{0.75}}
\renewcommand{{\dbltopfraction}}{{0.92}}
\renewcommand{{\dblfloatpagefraction}}{{0.75}}
\setcounter{{topnumber}}{{3}}
\setcounter{{bottomnumber}}{{2}}
\setcounter{{totalnumber}}{{4}}
\setcounter{{dbltopnumber}}{{2}}
\setlength{{\textfloatsep}}{{6pt plus 2pt minus 2pt}}
\setlength{{\floatsep}}{{5pt plus 2pt minus 2pt}}
\setlength{{\dbltextfloatsep}}{{6pt plus 2pt minus 2pt}}

\begin{{document}}

\title{{Compact Spectral-Statistical Features vs.\ Interval Quantiles for Machine-Sound and Bearing-Vibration Classification on FordA, FordB, and CWRU}}

\author{{Muhammad Irfan, Muhammad Rafael Al Fahrizal Daisuke, Naufal Ahmad Fakhriza, and Hasan Dwi Cahyono%
\thanks{{The authors are with the Department of Informatics, Faculty of Information Technology and Data Science (FATISDA), Universitas Sebelas Maret (UNS), Surakarta, Indonesia.}}}}

\maketitle

\begin{{abstract}}
Machinery monitoring from acoustic and vibration signals requires features that preserve discriminative power without excessive CPU cost. QUANT extracts 4,469 hierarchical interval quantiles, raising extraction and tree-fitting overhead on limited hardware. This paper compares a 48-dimensional Welch spectral-statistical set (Welch48) against QUANT, Catch22 (22 features, evaluated under both default $0.1$ and tuned $0.5$ ExtraTrees subsampling), and $L_2$-regularized Ridge classification on three benchmarks: FordA ($N=4{{,}}921$) and FordB ($N=4{{,}}446$, shifted noisy test split) automotive engine acoustics, and CWRU-10 ($N=4{{,}}000$, 10-class bearing vibration across 0 to 3 HP motor loads using non-overlapping 500-sample windows). Alongside 5-fold stratified cross-validation (CV), CWRU-10 uses Leave-One-Load-Out (LOLO) 4-fold group-CV on unseen loads. All models run under an identical 2-thread CPU cap. At baseline defaults ($N_s=256$, subsampling $0.1$), Welch48 matches QUANT within statistical uncertainty on FordA (${fa_wd['macro_f1_mean']:.2f}\%$ vs.\ ${fa_q['macro_f1_mean']:.2f}\%$, $p_{{\text{{Holm}}}}={t_fa_def['p_holm']:.3f}$) and FordB (${fb_wd['macro_f1_mean']:.2f}\%$ vs.\ ${fb_q['macro_f1_mean']:.2f}\%$, $p_{{\text{{Holm}}}}={t_fb_def['p_holm']:.3f}$). Shortening the Welch segment length to $N_s=128$ (six overlapping segments) and raising ExtraTrees subsampling to $0.5$ yields ${fa_wt['macro_f1_mean']:.2f}\%\pm{fa_wt['macro_f1_std']:.2f}\%$ Macro-F1 on FordA ($p_{{\text{{Holm}}}}={t_fa_tun['p_holm']:.3f}$ vs.\ QUANT), ${fb_wt['macro_f1_mean']:.2f}\%\pm{fb_wt['macro_f1_std']:.2f}\%$ on FordB (${m2_fb_wt['macro_f1']:.2f}\%$ on the official shifted split), ${cw5_wt['macro_f1_mean']:.2f}\%\pm{cw5_wt['macro_f1_std']:.2f}\%$ on CWRU-10 5-fold CV, and ${cwl_wt['macro_f1_mean']:.2f}\%\pm{cwl_wt['macro_f1_std']:.2f}\%$ on CWRU-10 LOLO ({cwl_err_wt} errors out of 4,000, vs.\ {cwl_err_q} for QUANT, {cwl_err_c22t} for Catch22 tuned, and {cwl_err_r} for Ridge). Batch extraction runs {min(b_q_ratios):.1f} to {max(b_q_ratios):.1f} times faster than QUANT, ExtraTrees fitting runs {fit_sp_min:.0f} to {fit_sp_max:.0f} times faster, and serialized models occupy {st_mb_w_min:.2f} to {st_mb_w_max:.2f} MB.
\end{{abstract}}

\begin{{IEEEkeywords}}
time-series classification, machine sound, bearing fault diagnosis, QUANT, Welch PSD, Catch22, ExtraTrees, FordA, FordB, CWRU
\end{{IEEEkeywords}}

\section{{Introduction}}
Acoustic and vibration recordings from automotive subsystems and rotating machinery can be treated as univariate time series for fault classification \cite{{forda,wcci,smith2015}}. When a diagnostic pipeline is intended to run on limited CPU resources, the choice of signal representation directly affects accuracy, stability under operating shifts, extraction latency, and model size.

QUANT \cite{{quant}} extracts quantiles over hierarchical dyadic intervals from four signal representations and feeds the resulting vector into Extremely Randomized Trees (ExtraTrees) \cite{{extratrees}}. On 500-sample signals, QUANT produces 4,469 features per instance. Although accurate on the UCR archive, that dimensionality increases both feature-extraction cost and tree-fitting time. Compact alternatives include Welch power spectral density (PSD) statistics \cite{{welch}} and Catch22 \cite{{catch22}}, which reduce dimensionality by 98.9\% to 99.5\%.

In broader time-series classification (TSC), fast deterministic convolutional transforms such as MiniROCKET \cite{{minirocket}}, MultiROCKET \cite{{multirocket}}, and HYDRA \cite{{hydra}} trade domain interpretability for high-dimensional random or competing kernel projections, as reviewed in the UCR Bake-off Redux \cite{{bakeoff}}. QUANT \cite{{quant}} achieves competitive accuracy without convolutions by summarizing interval distributions directly. In bearing diagnostics, surveys of CWRU fault classification highlight the prevalence of spectral and time-frequency pipelines \cite{{neupane}}, while benchmark audits caution that overlapping sliding windows and random splits cause severe data leakage across recordings \cite{{hendriks}}. Evaluating compact spectral features alongside interval quantiles under strict non-overlapping windowing and cross-load splits therefore clarifies whether low-dimensional signal descriptors remain viable against modern minimalist TSC baselines.

Prior single-dataset evaluation on FordA left two questions open. First, FordA contains minimal noise and matches train and test operating conditions, so it does not test whether compact spectral features hold up under noisy shifts or on multi-class vibration data from a different physical test rig. Second, pairing a 48-dimensional representation with the baseline ExtraTrees setting (subsampling fraction $0.1$) evaluates only 4 candidate features per node split, while a 256-point Welch window on a 500-point signal averages only two segments. Both choices may have inflated cross-fold variance in the earlier FordA study.

This paper extends that work with a controlled comparison across three public benchmarks: FordA (nominal automotive acoustics), FordB (automotive acoustics with a noisy, shifted test split), and CWRU-10 (10-class bearing vibration across four motor loads) \cite{{forda,wcci,smith2015,cwru}}. Feature representation changes are separated from classifier changes: QUANT+ExtraTrees serves as the baseline, Welch48+ExtraTrees and Catch22+ExtraTrees (evaluated at both $0.1$ and $0.5$ subsampling for a fair comparison) vary the feature set under the same ExtraTrees classifier, and QUANT+RidgeClassifierCV varies the classifier on the same QUANT features. Alongside replicating QUANT over 30 FordA resamples, all pipelines run on one unified 2-thread CPU environment with 5-fold stratified cross-validation (CV), Leave-One-Load-Out (LOLO) 4-fold group-CV on CWRU-10, paired and sample-level statistical tests, a $2\times 3$ sweep of Welch segment length and tree subsampling, feature-group ablations, and batch/streaming latency profiling.

\section{{Methods}}

\subsection{{Datasets and Evaluation Protocols}}
All three benchmarks are evaluated at a common window length of $L=500$ samples stored as single-precision floating point without per-sample rescaling. FordA originates from the IEEE WCCI 2008 automotive subsystem acoustic challenge \cite{{forda,wcci}} and contains 3,601 training and 1,320 test series ($N=4{{,}}921$) with labels $-1$ (normal) and $+1$ (symptom present). FordB comes from the same challenge and contains 3,636 training and 810 test series ($N=4{{,}}446$), where the official test split was recorded under altered operating conditions and higher background noise. Because physical sampling rates and recording durations are absent from the UCR headers for FordA and FordB, spectral frequencies are expressed in normalized cycles per sample ($f_s=1.0$).

CWRU-10 is constructed from the 12 kHz drive-end accelerometer recordings of the Case Western Reserve University Bearing Data Center \cite{{smith2015,cwru}}. Forty MATLAB archives cover 10 classes: Normal, Ball fault (B), Inner Race fault (IR), and Outer Race fault centered at 6:00 (OR) at fault diameters of 0.007, 0.014, and 0.021 in., each recorded at motor loads of 0, 1, 2, and 3 HP. File \texttt{{99\_Normal\_2.mat}} bundles two drive-end variables (\texttt{{X098\_DE\_time}} and \texttt{{X099\_DE\_time}}), so the channel matching the file record ID (\texttt{{X099\_DE\_time}}) is selected. Every archive is checked by SHA-256 hash and confirmed to contain at least 121,265 finite samples. The first 50,000 samples of each recording are partitioned into 100 non-overlapping 500-sample windows, giving $N=4{{,}}000$ instances (400 per class, 1,000 per load) with zero sliding-window overlap.

Four protocols are used. Protocol M1 replicates QUANT on FordA over 30 stratified benchmark resamples (resample 0 is the official split) to check consistency with the published reference \cite{{quant}}; this reference run was executed on Google Colab (2 threads, Python 3.13.18, scikit-learn 1.6.1). Protocol M2 evaluates all six pipelines on the official train and test splits of FordA (3,601/1,320) and FordB (3,636/810). Protocol M3 pools the official sets and applies 5-fold stratified CV (shuffled, random seed 42) to produce out-of-fold (OOF) predictions for FordA, FordB, and CWRU-10. Because random CV splits mix windows drawn from the same CWRU recording across train and test folds, CWRU-10 is also evaluated with LOLO 4-fold group-CV, in which each fold trains on three motor loads (3,000 windows) and tests only on the held-out fourth load (1,000 windows).

\subsection{{Feature Representations and Classifiers}}
Table~\ref{{tab:config}} lists the hyperparameters used across pipelines. To remove discrepancies across software versions, all M2, M3, LOLO, sensitivity, ablation, and latency measurements were executed in one unified runtime on {env['platform'].split('-')[0]} 11 powered by an {env['cpu_model']} CPU (8 cores / 16 logical threads, capped to 2 threads via environment variables and \texttt{{torch.set\_num\_threads(2)}}; Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, scikit-learn {env['sklearn']}, PyTorch {env['torch']}).

\begin{{table}}[t]
\centering
\caption{{Experimental Configurations and Hyperparameters}}
\label{{tab:config}}
\scriptsize
\renewcommand{{\arraystretch}}{{1.10}}
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabularx}}{{\columnwidth}}{{@{{}}p{{1.55cm}}>{{\raggedright\arraybackslash}}X@{{}}}}
\toprule
\textbf{{Component}} & \textbf{{Configuration}} \\
\midrule
QUANT & Depth 6, divisor 4; 4 representations (raw, smoothed 1st diff., 2nd diff., $|$rFFT$|$); 4,469D \\
Welch48 & $f_s=1.0$ cycles/sample, Hann window, 50\% overlap, constant detrend; $N_s=256$ (2 seg.) or $N_s=128$ (6 seg.); 8 time + 8 PSD + 32 bands (48D) \\
Catch22 & 22 canonical features via \texttt{{pycatch22}} (22D); ExtraTrees subsampling $0.1$ (def.) and $0.5$ (tuned) \\
ExtraTrees & 200 trees, entropy, no bootstrap, 2 threads, seed 0; subsampling $0.1$ (def.) or $0.5$ (tuned) \\
Ridge & StandardScaler (train only); 10 log-spaced $\alpha\in[10^{{-3}},10^3]$; efficient LOOCV (neg.\ MSE) \\
\bottomrule
\end{{tabularx}}
\end{{table}}

QUANT uses the upstream implementation from \cite{{quant}} (commit \texttt{{5956b72}}). The transformation is deterministic and accesses no class labels; supervised learning takes place entirely in the downstream classifier.

Welch48 combines eight time-domain shape statistics, eight PSD descriptors, and 32 relative bandpowers. The time-domain group consists of skewness, excess kurtosis, crest factor, impulse factor, shape factor, clearance factor, zero-crossing rate, and the RMS of the first difference. Using the Welch periodogram estimate $P_k$ at $K$ discrete bins $f_k\in[0,0.5]$ cycles/sample \cite{{welch}}, we form the scale-invariant normalized PSD $q_k$ and 32 uniform relative bandpowers $B_m$ ($m=1,\dots,32$):
\begin{{equation}}
q_k = \frac{{P_k}}{{\max\!\left(\sum_{{j=1}}^{{K}} P_j,\varepsilon\right)}}, \qquad
B_m = \sum_{{f_k \in \mathcal{{I}}_m}} q_k,
\label{{eq:welch_norm}}
\end{{equation}}
where $\varepsilon=10^{{-12}}$ and $\mathcal{{I}}_m$ partitions $[0,0.5]$ uniformly (with the final interval closed). Expressing frequency in normalized cycles/sample ($\tilde{{f}}_k = f_k / 0.5 \in [0,1]$) keeps the descriptor pipeline identical across FordA, FordB, and CWRU-10 despite missing physical sampling rates in the Ford archives. The eight PSD descriptors comprise the centroid, bandwidth, skewness, and kurtosis of $q_k$ over $\tilde{{f}}_k$, plus the 85\% cumulative roll-off, peak frequency, normalized Shannon entropy $H$, and spectral flatness $F$:
\begin{{equation}}
\begin{{aligned}}
H &= -\frac{{\sum_{{k=1}}^{{K}} q_k \ln \max(q_k,\varepsilon)}}{{\ln K}}, \\[4pt]
F &= \frac{{\exp\!\left(\frac{{1}}{{K}}\sum_{{k=1}}^{{K}} \ln \max(P_k,\varepsilon)\right)}}{{\max\!\left(\frac{{1}}{{K}}\sum_{{k=1}}^{{K}} P_k,\varepsilon\right)}}.
\end{{aligned}}
\label{{eq:spec_ent_flat}}
\end{{equation}}
On a 500-point signal with 50\% overlap, segment length $N_s=256$ averages only two periodogram segments ($\Delta f=1/256$, $K=129$), favoring frequency resolution over variance reduction. Shortening $N_s$ to $128$ averages six segments ($\Delta f=1/128$, $K=65$), lowering estimation variance.

Catch22 extracts 22 canonical features spanning distribution, autocorrelation, entropy, and fluctuation scaling via C-compiled routines in \texttt{{pycatch22}} \cite{{catch22}}. It provides an external compact baseline unrelated to Welch bandpowers.

ExtraTrees \cite{{extratrees}} fits 200 unpruned randomized trees using entropy splitting. At the default subsampling fraction of $0.1$, each split considers 447 candidate features for QUANT, $\lfloor 0.1\times 48\rfloor=4$ for Welch48, and $\lfloor 0.1\times 22\rfloor=2$ for Catch22. To ensure a fair comparison with Welch48 Tuned ($0.5$, 24 candidates/split), Catch22 is also evaluated with subsampling $0.5$ (11 candidates/split). The linear comparator applies RidgeClassifierCV \cite{{ridge,sklearn}} with $L_2$ regularization on standardized QUANT features, fitting the scaler strictly on training data. For binary tasks, ROC-AUC uses positive-class probabilities (ExtraTrees) or decision scores (Ridge). For 10-class CWRU-10, macro One-vs-Rest ROC-AUC uses predicted class probabilities (ExtraTrees) or row-wise softmax of decision scores (Ridge).

\subsection{{Statistical Evaluation}}
Macro-F1 is the primary metric across M2, M3, and LOLO, reported alongside balanced accuracy, ROC-AUC, and fitting time. Means and sample standard deviations ($\text{{ddof}}=1$) are computed over $k$ folds ($k=5$ for stratified CV; $k=4$ for LOLO). Two-sided paired $t$-tests compare each of the five comparators against QUANT+ExtraTrees ($\text{{df}}=k-1$), with Holm--Bonferroni correction across the five comparisons per evaluation at $\alpha=0.05$ \cite{{holm,scipy}}. To account for overlapping training sets across folds ($n_{{\text{{test}}}}/n_{{\text{{train}}}}=0.25$ for 5-fold; $1/3$ for LOLO), Nadeau--Bengio corrected statistics \cite{{nadeau}} are computed from the fold-wise Macro-F1 differences $d_i$ with sample mean $\bar{{d}}$ and variance $s_d^2$:
\begin{{equation}}
t_{{\text{{NB}}}} = \frac{{\bar{{d}}}}{{\sqrt{{\left(\frac{{1}}{{k}} + \frac{{n_{{\text{{test}}}}}}{{n_{{\text{{train}}}}}}\right) s_d^2}}}},
\label{{eq:nb}}
\end{{equation}}
evaluated against a two-sided $t$-distribution with $\text{{df}}=k-1$. Sample-level differences in discordant errors across all OOF predictions are evaluated with continuity-corrected McNemar tests. Because hypothesis tests with $p>0.05$ cannot prove equivalence, non-significant results are interpreted as absence of detected difference rather than equality.

\section{{Results}}

\subsection{{M1: QUANT Replication on FordA}}
Table~\ref{{tab:m1}} compares the 30-resample Google Colab replication against the published FordA accuracy figures \cite{{quant}}. The mean accuracy across 30 resamples is $96.81\%$ ($\text{{SD}}=0.46$ pp), within $-0.09$ pp of the reference value ($96.90\%$, $\text{{SD}}=0.53$ pp). On the official split, the replicated score differs by $-0.38$ pp ($96.74\%$ vs.\ $97.12\%$), compatible with library-level pseudo-random number generator differences.

\begin{{table}}[htbp]
\centering
\caption{{M1 FordA Replication Accuracy vs.\ Reference \cite{{quant}}}}
\label{{tab:m1}}
\footnotesize
\renewcommand{{\arraystretch}}{{1.10}}
\setlength{{\tabcolsep}}{{0pt}}
\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}lccc@{{}}}}
\toprule
\textbf{{Evaluation}} & \textbf{{Ref.\ \cite{{quant}}}} & \textbf{{Colab}} & \textbf{{Delta (pp)}} \\
\midrule
Official split & 97.12\% & 96.74\% & $-0.38$ \\
Mean (30 resamples) & 96.90\% & 96.81\% & $-0.09$ \\
SD (30 resamples) & 0.53 pp & 0.46 pp & --- \\
\bottomrule
\end{{tabular*}}
\end{{table}}

\subsection{{M2: Official Splits on FordA and FordB}}
Table~\ref{{tab:m2}} reports performance on the official holdout splits of FordA and FordB under the unified 2-thread runtime. Note that the $+0.08$ pp (1-sample) difference for QUANT+ET on FordA relative to Table~\ref{{tab:m1}} reflects running scikit-learn {env['sklearn']} locally rather than 1.6.1 on Colab. On FordA, Welch48 Tuned ($N_s=128$, subsampling $0.5$) reaches {m2_fa_wt['macro_f1']:.2f}\% Macro-F1 and {m2_fa_wt['roc_auc']:.4f} ROC-AUC, ahead of QUANT+ExtraTrees ({m2_fa_q['macro_f1']:.2f}\%) by $+{m2_fa_wt['macro_f1']-m2_fa_q['macro_f1']:.2f}$ pp with {m2_fa_fit_sp:.1f} times faster fitting, and ahead of Catch22 Tuned ({m2_fa_c22t['macro_f1']:.2f}\%) by $+{m2_fa_wt['macro_f1']-m2_fa_c22t['macro_f1']:.2f}$ pp. On FordB, where the official test split contains added noise and shifted operating conditions, all pipelines decline relative to pooled CV. Welch48 Tuned attains {m2_fb_wt['macro_f1']:.2f}\% Macro-F1 (ROC-AUC {m2_fb_wt['roc_auc']:.4f}), ahead of QUANT+ExtraTrees ({m2_fb_q['macro_f1']:.2f}\%, AUC {m2_fb_q['roc_auc']:.4f}) by $+{m2_fb_wt['macro_f1']-m2_fb_q['macro_f1']:.2f}$ pp, Catch22 Default ({m2_fb_c22['macro_f1']:.2f}\%) by $+{m2_fb_wt['macro_f1']-m2_fb_c22['macro_f1']:.2f}$ pp, and Catch22 Tuned ({m2_fb_c22t['macro_f1']:.2f}\%) by $+{m2_fb_wt['macro_f1']-m2_fb_c22t['macro_f1']:.2f}$ pp.

\begin{{table}}[htbp]
\centering
\caption{{M2 Official Split Results on FordA and FordB}}
\label{{tab:m2}}
\footnotesize
\renewcommand{{\arraystretch}}{{1.08}}
\setlength{{\tabcolsep}}{{0pt}}
\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}lcccc@{{}}}}
\toprule
\textbf{{Method}} & \textbf{{Acc.\ (\%)}} & \textbf{{F1 (\%)}} & \textbf{{AUC}} & \textbf{{Fit (s)}} \\
\midrule
{m2_tex}
\bottomrule
\end{{tabular*}}
\end{{table}}

\subsection{{M3 and LOLO: Cross-Domain Results and Statistical Tests}}
\begin{{table*}}[t]
\centering
\caption{{Unified Cross-Validation Results (Mean $\pm$ SD) on FordA, FordB, CWRU-10 (5-Fold), and CWRU-10 LOLO (4-Fold)}}
\label{{tab:m3}}
\scriptsize
\renewcommand{{\arraystretch}}{{0.98}}
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llcccc@{{}}}}
\toprule
\textbf{{Evaluation}} & \textbf{{Method}} & \textbf{{Bal.\ Acc.\ (\%)}} & \textbf{{Macro-F1 (\%)}} & \textbf{{ROC-AUC}} & \textbf{{Fit (s)}} \\
\midrule
{cv_tex}
\bottomrule
\end{{tabular*}}
\end{{table*}}

Table~\ref{{tab:m3}} and Fig.~\ref{{fig:cv_f1}} summarize 5-fold stratified CV on all three datasets plus LOLO 4-fold cross-load validation on CWRU-10. Welch48 Tuned achieves the highest mean Macro-F1, balanced accuracy, and ROC-AUC on all four evaluations: {fa_wt['macro_f1_mean']:.2f}\% $\pm$ {fa_wt['macro_f1_std']:.2f}\% on FordA, {fb_wt['macro_f1_mean']:.2f}\% $\pm$ {fb_wt['macro_f1_std']:.2f}\% on FordB, {cw5_wt['macro_f1_mean']:.2f}\% $\pm$ {cw5_wt['macro_f1_std']:.2f}\% on CWRU-10 5-fold CV ({cw5_err_wt} errors out of 4,000), and {cwl_wt['macro_f1_mean']:.2f}\% $\pm$ {cwl_wt['macro_f1_std']:.2f}\% on CWRU-10 LOLO. Raising Catch22 subsampling from $0.1$ to $0.5$ improves its Macro-F1 on FordA ({fa_c22d['macro_f1_mean']:.2f}\% to {fa_c22t['macro_f1_mean']:.2f}\%), CWRU-10 5-fold ({gcv(cv, 'CWRU10_5Fold', 'Catch22_ET')['macro_f1_mean']:.2f}\% to {cw5_c22t['macro_f1_mean']:.2f}\%), and CWRU-10 LOLO ({cwl_c22d['macro_f1_mean']:.2f}\% to {cwl_c22t['macro_f1_mean']:.2f}\%), yet Catch22 Tuned still trails Welch48 Tuned by $3.08$ to $6.35$ pp across all four evaluations. Fitting time for Welch48 Tuned ranges from {min(fit_wt_vals):.2f} s to {max(fit_wt_vals):.2f} s, which is {fit_sp_min:.0f} to {fit_sp_max:.0f} times faster than QUANT+ExtraTrees ({min(fit_q_vals):.2f} s to {max(fit_q_vals):.2f} s).

\begin{{figure}}[t]
\centering
\includegraphics[width=0.86\columnwidth]{{fig1_cv_f1.png}}
\caption{{Macro-F1 (mean $\pm$ SD across folds) on FordA, FordB, CWRU-10 (5-fold CV), and CWRU-10 (LOLO cross-load). Dotted line marks 100\%.}}
\label{{fig:cv_f1}}
\end{{figure}}

CWRU-10 exposes a sharp gap between random CV and cross-load validation for linear classification. QUANT+Ridge reaches {cw5_r['macro_f1_mean']:.2f}\% $\pm$ {cw5_r['macro_f1_std']:.2f}\% when windows from the same load appear in both training and test folds, but drops to {cwl_r['macro_f1_mean']:.2f}\% $\pm$ {cwl_r['macro_f1_std']:.2f}\% under LOLO, indicating sensitivity of linear hyperplanes on QUANT features to load-dependent amplitude shifts. ExtraTrees on normalized Welch48 features remains above 99.1\% under the same cross-load split.

\begin{{table*}}[t]
\centering
\caption{{Statistical Tests Against QUANT+ExtraTrees (Holm-Adjusted Across Five Comparators per Evaluation)}}
\label{{tab:ttest}}
\scriptsize
\renewcommand{{\arraystretch}}{{0.98}}
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llcccccc@{{}}}}
\toprule
\textbf{{Evaluation}} & \textbf{{Comparator}} & \textbf{{$\Delta$ (pp)}} & \textbf{{$t$ (df)}} & \textbf{{$p_{{\text{{Holm}}}}$}} & \textbf{{$t_{{\text{{NB}}}}$ ($p_{{\text{{NB}}}}$)}} & \textbf{{McNemar ($b/c$)}} & \textbf{{$p_{{\text{{McNemar}}}}$}} \\
\midrule
{test_tex}
\bottomrule
\end{{tabular*}}
\end{{table*}}

Table~\ref{{tab:ttest}} lists the paired and sample-level tests against QUANT+ExtraTrees (Holm-adjusted across five comparators per evaluation). At the default setting ($N_s=256$, subsampling $0.1$), Welch48 shows no statistically significant Macro-F1 difference on FordA ($p_{{\text{{Holm}}}}={t_fa_def['p_holm']:.3f}$) or FordB ($p_{{\text{{Holm}}}}={t_fb_def['p_holm']:.3f}$), and fewer discordant OOF errors on CWRU-10 LOLO ($b/c={int(t_cwl_def['mcnemar_b'])}/{int(t_cwl_def['mcnemar_c'])}$, $p_{{\text{{McNemar}}}}={t_cwl_def['mcnemar_p']:.4f}$). With the tuned setting ($N_s=128$, subsampling $0.5$), Welch48 scores higher than QUANT+ExtraTrees on FordA under all three criteria ($+{t_fa_tun['delta_pp']:.2f}$ pp, $p_{{\text{{Holm}}}}={t_fa_tun['p_holm']:.3f}$, $p_{{\text{{NB}}}}={t_fa_tun['p_nb']:.3f}$, McNemar $b/c={int(t_fa_tun['mcnemar_b'])}/{int(t_fa_tun['mcnemar_c'])}$, $p={t_fa_tun['mcnemar_p']:.3f}$). On FordB, the $+{t_fb_tun['delta_pp']:.2f}$ pp Macro-F1 gain reaches $p_{{\text{{Holm}}}}={t_fb_tun['p_holm']:.3f}$ ($p_{{\text{{raw}}}}={t_fb_tun['p_raw']:.3f}$) at fold level and $b/c={int(t_fb_tun['mcnemar_b'])}/{int(t_fb_tun['mcnemar_c'])}$ ($p_{{\text{{McNemar}}}}={t_fb_tun['mcnemar_p']:.4f}$) at sample level. On CWRU-10 LOLO, the fold-level test has low power ($\text{{df}}=3$, $p_{{\text{{Holm}}}}={t_cwl_tun['p_holm']:.3f}$), while McNemar finds {int(t_cwl_tun['mcnemar_b'])} vs.\ {int(t_cwl_tun['mcnemar_c'])} discordant errors ($p_{{\text{{McNemar}}}}={fmt_p_tex(t_cwl_tun['mcnemar_p']).strip('$')}$). Both Catch22 Default and Catch22 Tuned score significantly below QUANT+ExtraTrees on all three 5-fold benchmarks ($p_{{\text{{Holm}}}}\le {max_catch_5f_p:.4f}$).

\subsection{{Welch Segment Length and Subsampling Sensitivity}}
\label{{sec:sensitivity}}
Table~\ref{{tab:sens}} and Fig.~\ref{{fig:sens}} report the $2\times 3$ grid over $N_s\in\{{128,256\}}$ and ExtraTrees subsampling $\in\{{0.1,\text{{sqrt}},0.5\}}$ (corresponding to 4, 6, and 24 candidate features per split for Welch48). The $(256, 0.1)$ and $(128, 0.5)$ rows match Table~\ref{{tab:m3}} identically.

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.82\textwidth]{{fig2_sensitivity.png}}
\caption{{Effect of Welch segment length ($N_s=128$ vs.\ $256$) and ExtraTrees subsampling fraction (candidate features/split in parentheses) on (a) FordA (5-fold), (b) FordB (5-fold), and (c) CWRU-10 (LOLO). Dashed lines and shaded bands show QUANT+ET mean $\pm$ SD; dotted line in (c) marks 100\%.}}
\label{{fig:sens}}
\end{{figure*}}

\begin{{table}}[htbp]
\centering
\caption{{Welch48 Sensitivity Grid (Macro-F1 \% Mean $\pm$ SD)}}
\label{{tab:sens}}
\scriptsize
\renewcommand{{\arraystretch}}{{1.10}}
\setlength{{\tabcolsep}}{{0pt}}
\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}lcccc@{{}}}}
\toprule
\textbf{{$N_s$, sub.}} & \textbf{{FordA}} & \textbf{{FordB}} & \textbf{{CWRU 5F}} & \textbf{{CWRU LOLO}} \\
\midrule
{sens_tex}
\bottomrule
\end{{tabular*}}
\end{{table}}

At each fixed subsampling fraction, shortening $N_s$ from 256 to 128 raises mean Macro-F1 in all 12 paired settings across the four evaluations (gains of $+{min(ab_deltas):.2f}$ to $+{max(ab_deltas):.2f}$ pp on FordA and FordB, and $+{min(cwl_deltas):.2f}$ to $+{max(cwl_deltas):.2f}$ pp on CWRU-10 LOLO). Cross-fold SD also drops across the board: from 0.74 to 0.24 pp on FordA (at $0.5$), from 0.87 to 0.41 pp on FordB (at $0.1$), and from 1.21 to 0.50 pp on CWRU-10 LOLO (at $\text{{sqrt}}$). Increasing subsampling from $0.1$ to $\text{{sqrt}}$ or $0.5$ provides additional stability with modest fitting overhead. On CWRU-10 LOLO, ($128,\text{{sqrt}}$) reaches the highest observed score (${cwl_best_sens['macro_f1_mean']:.2f}\%\pm{cwl_best_sens['macro_f1_std']:.2f}\%$), within 0.10 pp of the uniform tuned configuration ($128,0.5$).

\section{{Discussion}}

\subsection{{Computational Cost and Model Size}}
Tables~\ref{{tab:latency}} and \ref{{tab:stream}} and Fig.~\ref{{fig:latency}} report cold-start batch extraction and single-sample streaming timings on the same 2-thread CPU runtime. In batch mode, Welch48 ($N_s=128$) runs in ${min(b_w128_ms):.3f}$ to ${max(b_w128_ms):.3f}$ ms/sample ({min(b_w128_sps):,.0f} to {max(b_w128_sps):,.0f} samples/s), which is {min(b_q_ratios):.1f} to {max(b_q_ratios):.1f} times faster than QUANT and {min(b_c_ratios):.1f} to {max(b_c_ratios):.1f} times faster than Catch22. Vectorized NumPy/SciPy FFT computation across the full batch accounts for this gap.

\begin{{table}}[htbp]
\centering
\caption{{Cold-Start Batch Extraction Latency (ms/sample)}}
\label{{tab:latency}}
\footnotesize
\renewcommand{{\arraystretch}}{{1.02}}
\setlength{{\tabcolsep}}{{0pt}}
\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}lcccc@{{}}}}
\toprule
\textbf{{Extractor}} & \textbf{{FordA}} & \textbf{{FordB}} & \textbf{{CWRU}} & \textbf{{vs.\ QUANT}} \\
\midrule
{lat_tex}
\bottomrule
\end{{tabular*}}
\end{{table}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.75\columnwidth]{{fig3_latency.png}}
\caption{{Cold-start batch feature extraction latency (log scale, ms/sample) across FordA ($N=1{{,}}320$), FordB ($N=810$), and CWRU-10 ($N=1{{,}}000$) on 2 CPU threads.}}
\label{{fig:latency}}
\end{{figure}}

In unbatched single-sample streaming (Table~\ref{{tab:stream}}), Welch48 extraction takes {st_ext_w_min:.2f} to {st_ext_w_max:.2f} ms per sample compared with {st_ext_q_min:.2f} to {st_ext_q_max:.2f} ms for QUANT (about {st_ext_sp:.0f} times faster), lowering total end-to-end latency from {st_tot_q_min:.2f}--{st_tot_q_max:.2f} ms to {st_tot_w_min:.2f}--{st_tot_w_max:.2f} ms. Catch22 achieves lower single-sample extraction time ({st_fa_c22['extract_ms_mean']:.2f}--{st_cw_c22t['extract_ms_mean']:.2f} ms) because its C extension avoids Python-level per-call SciPy setup, but it yields lower accuracy and produces larger serialized forests ({st_fa_c22['model_size_mb']:.2f} MB at $0.1$ and {st_fa_c22t['model_size_mb']:.2f} MB at $0.5$ on FordA, vs.\ {st_fa_wt['model_size_mb']:.2f} MB for Welch48 Tuned). Moving Welch48 from ($256,0.1$) to ($128,0.5$) reduces serialized model size by a factor of {mb_red_fa:.1f} on FordA ({st_fa_wd['model_size_mb']:.2f} to {st_fa_wt['model_size_mb']:.2f} MB) and {mb_red_cw:.1f} on CWRU-10 ({st_cw_wd['model_size_mb']:.2f} to {st_cw_wt['model_size_mb']:.2f} MB), because allowing 24 candidate features per split leads to shallower trees.

\begin{{table}}[htbp]
\centering
\caption{{Single-Sample Streaming Latency (200 Samples) and Model Size}}
\label{{tab:stream}}
\footnotesize
\renewcommand{{\arraystretch}}{{1.00}}
\setlength{{\tabcolsep}}{{0pt}}
\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}lccccc@{{}}}}
\toprule
\textbf{{Method}} & \textbf{{Ext.\ (ms)}} & \textbf{{Pred.\ (ms)}} & \textbf{{Tot.\ (ms)}} & \textbf{{samp/s}} & \textbf{{MB}} \\
\midrule
{stream_tex}
\bottomrule
\end{{tabular*}}
\end{{table}}

\subsection{{Feature Ablation and Error Analysis}}
Table~\ref{{tab:ablation}} and Fig.~\ref{{fig:ablation}} break down Welch48 into its three feature groups across both physical domains. On FordA and FordB, the eight time-domain shape statistics alone achieve 68.26\% to 73.17\% Macro-F1, whereas the 40 spectral features achieve 96.81\% to 97.46\% on FordA and 92.17\% to 93.03\% on FordB. Adding the eight time-domain features gives small gains on FordB ($+{min(fb_abl_d):.2f}$ to $+{max(fb_abl_d):.2f}$ pp) and leaves FordA nearly unchanged (${min(fa_abl_d):.2f}$ to ${max(fa_abl_d):.2f}$ pp).

\begin{{table}}[htbp]
\centering
\caption{{Feature-Group Ablation (Macro-F1 \% Mean $\pm$ SD)}}
\label{{tab:ablation}}
\footnotesize
\renewcommand{{\arraystretch}}{{1.00}}
\setlength{{\tabcolsep}}{{0pt}}
\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}lccc@{{}}}}
\toprule
\textbf{{Feature subset}} & \textbf{{FordA (5F)}} & \textbf{{FordB (5F)}} & \textbf{{CWRU (LOLO)}} \\
\midrule
{abl_tex}
\bottomrule
\end{{tabular*}}
\end{{table}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.75\columnwidth]{{fig4_ablation.png}}
\caption{{Feature-group ablation under tuned settings ($N_s=128$, subsampling $0.5$) across FordA, FordB, and CWRU-10 LOLO. Dotted line marks 100\%.}}
\label{{fig:ablation}}
\end{{figure}}

On CWRU-10 LOLO, the pattern differs. Because localized bearing faults generate repeated impulsive impacts, the eight time-domain features reach 85.75\% to 87.83\% on their own. At the same time, the 32 relative bandpowers alone reach 99.60\% to 99.65\% under unseen motor loads. Normalizing each band by total PSD power reduces sensitivity to load-driven amplitude changes.

\begin{{figure}}[t]
\centering
\includegraphics[width=0.78\columnwidth]{{fig5_cm_binary.png}}
\caption{{Out-of-fold binary confusion matrices on FordA ($N=4{{,}}921$) and FordB ($N=4{{,}}446$) comparing QUANT+ET and Welch48 Tuned ($N_s=128$, subsampling $0.5$).}}
\label{{fig:cm_binary}}
\end{{figure}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.62\textwidth]{{fig6_cm_cwru_lolo.png}}
\caption{{Out-of-fold confusion matrices on CWRU-10 LOLO ($N=4{{,}}000$, 400 windows/class) with row-normalized shading and exact integer sample counts: (a) QUANT+ExtraTrees ({cwl_err_q} errors) and (b) Welch48 Tuned ({cwl_err_wt} errors).}}
\label{{fig:cm_cwru}}
\end{{figure*}}

Figs.~\ref{{fig:cm_binary}} and \ref{{fig:cm_cwru}} show the OOF confusion matrices for QUANT+ExtraTrees and Welch48 Tuned. On FordA ($N=4{{,}}921$), total errors fall from {fa_cm_q[0][1]+fa_cm_q[1][0]} for QUANT ({fa_cm_q[0][1]} FP, {fa_cm_q[1][0]} FN) and {fa_cm_wd[0][1]+fa_cm_wd[1][0]} for Welch48 Default ({fa_cm_wd[0][1]} FP, {fa_cm_wd[1][0]} FN) to {fa_cm_wt[0][1]+fa_cm_wt[1][0]} for Welch48 Tuned ({fa_cm_wt[0][1]} FP, {fa_cm_wt[1][0]} FN). Comparing impulse statistics on FordA's {imp_t['fn_count']} tuned FN cases against the {imp_t['tp_count']:,} TP cases shows similar distributions: excess kurtosis is ${imp_t['fn_kurt_mean']:.3f}\pm{imp_t['fn_kurt_std']:.2f}$ versus ${imp_t['tp_kurt_mean']:.3f}\pm{imp_t['tp_kurt_std']:.2f}$, and crest factor is ${imp_t['fn_crest_mean']:.2f}\pm{imp_t['fn_crest_std']:.2f}$ versus ${imp_t['tp_crest_mean']:.2f}\pm{imp_t['tp_crest_std']:.2f}$. Residual false negatives therefore do not appear tied to suppressed high-amplitude transients.

On FordB ($N=4{{,}}446$), Welch48 Tuned lowers total errors from {fb_cm_q[0][1]+fb_cm_q[1][0]} (QUANT: {fb_cm_q[0][1]} FP, {fb_cm_q[1][0]} FN) to {fb_cm_wt[0][1]+fb_cm_wt[1][0]} ({fb_cm_wt[0][1]} FP, {fb_cm_wt[1][0]} FN), a reduction of 54 missed faults. On CWRU-10 LOLO ($N=4{{,}}000$), Fig.~\ref{{fig:cm_cwru}} reports exact sample counts per cell: QUANT commits {cwl_err_q} errors (concentrated in IR014 predicted as B014, 18 cases, and B021 predicted as IR014, 15 cases), whereas Welch48 Tuned commits {cwl_err_wt} errors (largest off-diagonal cell: 9 IR014 cases predicted as B014, with single-sample errors in B021, OR014, and OR021). By comparison, Catch22 Default commits {cwl_err_c22} errors, Catch22 Tuned commits {cwl_err_c22t} errors, and QUANT+Ridge commits {cwl_err_r} errors (including 71 IR014 windows predicted as Normal).

\subsection{{Limitations}}
Four limitations apply to these results. First, FordA and FordB lack vehicle or recording-session identifiers, so group-CV by physical source could only be carried out on CWRU-10. Second, as noted by Hendriks \textit{{et al.}} \cite{{hendriks}}, CWRU LOLO separates motor loads yet still shares the same physical test-rig bearings across folds under relatively clean, constant-load laboratory conditions; evaluation on lower-SNR industrial audio such as MIMII \cite{{mimii}} and cross-bearing variable-speed vibration benchmarks such as Paderborn \cite{{paderborn}} remains future work. Third, the tuned Welch48 configuration ($N_s=128$, subsampling $0.5$) was evaluated on the same CV folds used in the $2\times 3$ sensitivity sweep rather than via nested CV, which may introduce slight selection optimism; however, $N_s=128$ improves Macro-F1 across all 12 paired grid cells and on both independent official holdout splits (Table~\ref{{tab:m2}}). Fourth, feature-group ablations vary feature dimension alongside ExtraTrees candidate counts, and non-significant Holm $p$-values cannot establish formal equivalence without pre-specified equivalence margins (e.g., TOST).

\section{{Conclusion}}
This study compared Welch48 (48 features) against QUANT (4,469 features), Catch22 (22 features at $0.1$ and $0.5$ subsampling), and Ridge classification on FordA, FordB, and CWRU-10 under a unified 2-thread CPU runtime. At baseline defaults ($N_s=256$, subsampling $0.1$), Welch48 matches QUANT within statistical uncertainty on FordA and FordB while reducing fitting time. Shortening the Welch segment length to $N_s=128$ (six overlapping segments) and raising ExtraTrees subsampling to $0.5$ produces the highest Macro-F1 and ROC-AUC on all four evaluations: {fa_wt['macro_f1_mean']:.2f}\% on FordA ($p_{{\text{{Holm}}}}={t_fa_tun['p_holm']:.3f}$ vs.\ QUANT), {fb_wt['macro_f1_mean']:.2f}\% on FordB ({m2_fb_wt['macro_f1']:.2f}\% on the official shifted split), {cw5_wt['macro_f1_mean']:.2f}\% on CWRU-10 5-fold CV, and {cwl_wt['macro_f1_mean']:.2f}\% on CWRU-10 LOLO ({cwl_err_wt} errors out of 4,000). Catch22 Tuned still trails Welch48 Tuned by $3.08$ to $6.35$ pp. Alongside those scores, Welch48 executes batch extraction {min(b_q_ratios):.1f} to {max(b_q_ratios):.1f} times faster than QUANT, trains ExtraTrees {fit_sp_min:.0f} to {fit_sp_max:.0f} times faster, and stores forests in {st_mb_w_min:.2f} to {st_mb_w_max:.2f} MB. Within these three benchmarks, normalized Welch spectral features with balanced tree subsampling offer an accurate and low-cost alternative to high-dimensional interval quantiles.

\section*{{Data Availability and Reproducibility}}
{{\raggedright
FordA and FordB are available from the UEA/UCR Time Series Archive \cite{{forda}}, and CWRU-10 from the Case Western Reserve University Bearing Data Center \cite{{cwru}}. Source code, notebooks (M1 to M3), CWRU SHA-256 manifests, experiment scripts, and logs are available at \url{{https://github.com/RafaelDaisukee/quant-forda-replication}} and \url{{https://drive.google.com/drive/folders/1-11ILfh0fZx3R7f3XLLw6wMtvwK02qR-}}.
}}

\begin{{thebibliography}}{{21}}
\setlength{{\itemsep}}{{0pt plus 0.2pt}}
\setlength{{\parsep}}{{0pt}}

\bibitem{{forda}}
H. A. Dau \textit{{et al.}}, ``The UCR time series archive,'' \textit{{IEEE/CAA J. Autom. Sinica}}, vol. 6, no. 6, pp. 1293--1305, 2019. [Online]. Available: \url{{https://www.timeseriesclassification.com/}}.

\bibitem{{wcci}}
IEEE World Congress on Computational Intelligence (WCCI), ``Competition on Performance Challenge: Classifying Automotive Subsystem Symptoms from Acoustic Data,'' Hong Kong, 2008.

\bibitem{{smith2015}}
W. A. Smith and R. B. Randall, ``Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study,'' \textit{{Mech.\ Syst.\ Signal Process.}}, vol. 64--65, pp. 100--131, 2015, doi: 10.1016/j.ymssp.2015.04.021.

\bibitem{{quant}}
A. Dempster, D. F. Schmidt, and G. I. Webb, ``QUANT: a minimalist interval method for time series classification,'' \textit{{Data Min.\ Knowl.\ Discov.}}, vol. 38, pp. 2377--2402, 2024, doi: 10.1007/s10618-024-01036-9.

\bibitem{{extratrees}}
P. Geurts, D. Ernst, and L. Wehenkel, ``Extremely randomized trees,'' \textit{{Mach.\ Learn.}}, vol. 63, pp. 3--42, 2006, doi: 10.1007/s10994-006-6226-1.

\bibitem{{welch}}
P. D. Welch, ``The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms,'' \textit{{IEEE Trans.\ Audio Electroacoust.}}, vol. 15, no. 2, pp. 70--73, 1967, doi: 10.1109/TAU.1967.1161901.

\bibitem{{catch22}}
C. H. Lubba, S. S. Sethi, P. Knaute, S. R. Schultz, B. D. Fulcher, and N. S. Jones, ``catch22: CAnonical Time-series CHaracteristics,'' \textit{{Data Min.\ Knowl.\ Discov.}}, vol. 33, pp. 1821--1852, 2019, doi: 10.1007/s10618-019-00647-x.

\bibitem{{minirocket}}
A. Dempster, D. F. Schmidt, and G. I. Webb, ``MiniRocket: A very fast (almost) deterministic transform for time series classification,'' in \textit{{Proc. 27th ACM SIGKDD Conf. Knowledge Discovery and Data Mining}}, 2021, pp. 248--257, doi: 10.1145/3447548.3467231.

\bibitem{{multirocket}}
C. W. Tan, A. Dempster, C. Bergmeir, and G. I. Webb, ``MultiRocket: multiple pooling operators and transformations for fast and effective time series classification,'' \textit{{Data Min.\ Knowl.\ Discov.}}, vol. 36, pp. 1623--1646, 2022, doi: 10.1007/s10618-022-00844-1.

\bibitem{{hydra}}
A. Dempster, D. F. Schmidt, and G. I. Webb, ``Hydra: competing convolutional kernels for fast and accurate time series classification,'' \textit{{Data Min.\ Knowl.\ Discov.}}, vol. 37, no. 5, pp. 1779--1805, 2023, doi: 10.1007/s10618-023-00939-3.

\bibitem{{bakeoff}}
M. Middlehurst, P. Sch\"afer, and A. Bagnall, ``Bake off redux: a review and experimental evaluation of recent time series classification algorithms,'' \textit{{Data Min.\ Knowl.\ Discov.}}, vol. 38, no. 4, pp. 1958--2031, 2024, doi: 10.1007/s10618-024-01022-1.

\bibitem{{neupane}}
D. Neupane and J. Seok, ``Bearing fault detection and diagnosis using Case Western Reserve University dataset with deep learning approaches: A review,'' \textit{{IEEE Access}}, vol. 8, pp. 93155--93178, 2020, doi: 10.1109/ACCESS.2020.2990528.

\bibitem{{hendriks}}
J. Hendriks, P. Dumond, and D. Knox, ``Towards better benchmarking using the CWRU bearing fault dataset,'' \textit{{Mech.\ Syst.\ Signal Process.}}, vol. 169, art. 108732, 2022, doi: 10.1016/j.ymssp.2021.108732.

\bibitem{{cwru}}
Case Western Reserve University Bearing Data Center, ``12k Drive End Bearing Fault Data.'' [Online]. Available: \url{{https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data}}.

\bibitem{{ridge}}
A. E. Hoerl and R. W. Kennard, ``Ridge regression: Biased estimation for nonorthogonal problems,'' \textit{{Technometrics}}, vol. 12, no. 1, pp. 55--67, 1970, doi: 10.1080/00401706.1970.10488634.

\bibitem{{sklearn}}
F. Pedregosa \textit{{et al.}}, ``Scikit-learn: Machine learning in Python,'' \textit{{J.\ Mach.\ Learn.\ Res.}}, vol. 12, pp. 2825--2830, 2011.

\bibitem{{holm}}
S. Holm, ``A simple sequentially rejective multiple test procedure,'' \textit{{Scand.\ J.\ Stat.}}, vol. 6, no. 2, pp. 65--70, 1979.

\bibitem{{scipy}}
P. Virtanen \textit{{et al.}}, ``SciPy 1.0: Fundamental algorithms for scientific computing in Python,'' \textit{{Nature Methods}}, vol. 17, pp. 261--272, 2020, doi: 10.1038/s41592-019-0686-2.

\bibitem{{nadeau}}
C. Nadeau and Y. Bengio, ``Inference for the generalization error,'' \textit{{Mach.\ Learn.}}, vol. 52, no. 3, pp. 239--281, 2003, doi: 10.1023/A:1024068612665.

\bibitem{{mimii}}
H. Purohit \textit{{et al.}}, ``MIMII Dataset: Sound dataset for malfunctioning industrial machine investigation and inspection,'' in \textit{{Proc.\ DCASE Workshop}}, 2019, pp. 209--213.

\bibitem{{paderborn}}
C. Lessmeier, J. K. Kimotho, D. Zimmer, and W. Sextro, ``Condition monitoring of bearing damage in electromechanical drive systems by using motor current signals of electric motors,'' in \textit{{Proc.\ PHM Soc.\ Eur.\ Conf.}}, vol. 3, no. 1, 2016.

\end{{thebibliography}}

\end{{document}}
"""
    (OUT_DIR / "main.tex").write_text(tex, encoding="utf-8")
    print("Wrote", OUT_DIR / "main.tex")

    pngs = [
        "fig1_cv_f1.png",
        "fig2_sensitivity.png",
        "fig3_latency.png",
        "fig4_ablation.png",
        "fig5_cm_binary.png",
        "fig6_cm_cwru_lolo.png",
    ]
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_DIR / "main.tex", arcname="main.tex")
        for p in pngs:
            zf.write(OUT_DIR / p, arcname=p)
    print(f"Packaged {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_latex()
