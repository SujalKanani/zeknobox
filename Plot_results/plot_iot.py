"""IoT attack-detection figure for the chi-square test (HAI and ORNL).

Reads the Chi2 runs labelled iot_s<C0>_c2s<C2>_upper (datasets iot_hai_sumsq and
iot_ornl_sumsq: statistic of the lab run.py, chi2 = sum z^2, df = k, upper tail) and
the CSV rows' timestamp and attack_status, then writes:
    iot_results.xlsx         one row per dataset x CSV row x scale setting
    zkp_iot_results.pdf      p-value per time window (log scale), SciPy and ZKP, alpha line;
                             dark = SciPy and ZKP p < alpha, light = SciPy only

    PY=/path/to/micromamba/envs/zkpenv/bin/python
    $PY plot_iot.py                       # ALPHA 0.001
    $PY plot_iot.py --alpha 0.0003
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CHI2 = HERE.parent / "Chi2"
DATASETS = {"iot_hai_sumsq": ("HAI", "IOT_HAI_data.csv"), "iot_ornl_sumsq": ("ORNL", "IOT_ORNL_data.csv")}
COLORS = ["#F28E2B", "#0F7B6C", "#225B87", "#D62839"]
MARKERS = ["o", "v", "s", "D"]


def collect():
    rows = []
    for d in sorted((CHI2 / "runs").glob("chi2__*iot_*_c2s*_upper__*")):
        if not (d / "results.csv").exists():
            print(f"skip (no results.csv): {d.name}")
            continue
        cfg = json.load(open(d / "run_config.json"))
        s = cfg.get("settings", cfg)
        r = pd.read_csv(d / "results.csv")
        r = r[(r["tail"] == "upper") & r["dataset"].isin(DATASETS)].copy()
        r["config"] = f"{s['SCALE_C0']}/{s['SCALE_C1']}/{s['SCALE_C2']}"
        r["run_id"] = d.name
        rows.append(r)
        print(f"use {r['config'].iat[0] if len(r) else '?'}  {len(r)} rows  {d.name}")
    R = pd.concat(rows, ignore_index=True)
    # later run of the same setting wins
    R = R.drop_duplicates(["dataset", "test", "config"], keep="last")
    R["row"] = R["test"].astype(str).str.extract(r"(\d+)$")[0].astype(int)
    meta = []
    for ds, (_, csv) in DATASETS.items():
        c = pd.read_csv(CHI2 / "examples" / "raw" / csv)
        meta.append(pd.DataFrame({"dataset": ds, "row": np.arange(1, len(c) + 1),
                                  "timestamp": c["timestamp"], "attack_status": c["attack_status"],
                                  "k": [len(ast.literal_eval(z)) for z in c["zbar"]]}))
    return R.merge(pd.concat(meta), on=["dataset", "row"], how="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=0.001)
    a = ap.parse_args()
    R = collect()
    R["detect_scipy"] = (R["p_scipy"] < a.alpha).map({True: "attack", False: "normal"})
    R["detect_zkp"] = (R["p_zkp"] < a.alpha).map({True: "attack", False: "normal"})
    cols = ["dataset", "row", "timestamp", "attack_status", "config", "k", "df", "chi2_scipy", "chi2_zkp",
            "abs_err_chi2", "p_scipy", "p_zkp", "abs_err_p", "detect_scipy", "detect_zkp", "data_sha256"]
    X = R[cols].sort_values(["dataset", "config", "row"])
    X.to_excel(HERE / "iot_results.xlsx", sheet_name="iot_results", index=False)
    print(f"wrote {HERE / 'iot_results.xlsx'} ({len(X)} rows)")
    print(X.groupby(["dataset", "config"]).apply(
        lambda g: pd.Series({"mean_err": g.abs_err_p.mean(), "max_err": g.abs_err_p.max(),
                             "zeros": int((g.p_zkp <= 0).sum()),
                             "same_decision": f"{int((g.detect_scipy == g.detect_zkp).sum())}/{len(g)}"}),
        include_groups=False).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    for f in sorted((HERE / "fonts").glob("*.ttf")):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman",
                         "font.weight": "normal", "axes.titleweight": "normal", "figure.titleweight": "normal",
                         "font.size": 17, "xtick.labelsize": 17, "ytick.labelsize": 17,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "pdf.fonttype": 42})
    cfgs = sorted(R["config"].unique(), key=lambda c: tuple(int(x) for x in c.split("/")))
    style = {c: dict(color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)]) for i, c in enumerate(cfgs)}
    pos = pd.concat([R["p_scipy"], R["p_zkp"]])
    floor = 10 ** (np.floor(np.log10(pos[pos > 0].min())) - 0.6)

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(16, 6.3))
    navy = "#14325C"
    for ax, (ds, (title, _)), tag in zip(np.atleast_1d(axes), DATASETS.items(), "abcd"):
        g = R[R["dataset"] == ds]
        ref = g.drop_duplicates("row").sort_values("row")
        pp = pd.concat([g["p_scipy"], g["p_zkp"]])
        floor = 10 ** (np.floor(np.log10(pp[pp > 0].min())) - 0.6)   # per panel: p = 0 drawn here
        t = pd.to_datetime(ref["timestamp"]).to_numpy()
        step = np.median(np.diff(t)) if len(t) > 1 else np.timedelta64(120, "s")
        tz = dict(zip(ref["row"], t))
        # shading: dark = SciPy and every ZKP setting give p < alpha; light = SciPy only
        zk = g.groupby("row")["p_zkp"].max()
        for rw, ps in zip(ref["row"], ref["p_scipy"]):
            if ps < a.alpha:
                both = zk[rw] < a.alpha
                ax.axvspan(tz[rw] - step / 2, tz[rw] + step / 2, color="#C8102E",
                           alpha=0.32 if both else 0.12, lw=0, zorder=0)
        ax.plot(t, ref["p_scipy"], "-", color=navy, lw=1.8, marker="o", ms=6, zorder=4)
        nzero = 0
        for c in cfgs:
            h = g[g["config"] == c].sort_values("row")
            th = np.array([tz[x] for x in h["row"]])
            pz = h["p_zkp"].to_numpy()
            nz = pz > 0
            ax.plot(th, np.where(nz, pz, np.nan), "-", color=style[c]["color"], lw=1.6, zorder=3)
            ax.scatter(th[nz], pz[nz], s=120, color=style[c]["color"], marker=style[c]["marker"],
                       edgecolors="white", linewidths=0.6, zorder=3)
            ax.scatter(th[~nz], [floor] * int((~nz).sum()), s=140, facecolors="none",
                       edgecolors=style[c]["color"], marker=style[c]["marker"], linewidths=1.6, zorder=5)
            nzero = max(nzero, int((~nz).sum()))
        ax.axhline(a.alpha, color="#C8102E", ls="--", lw=1.6, zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(floor / 2.2, 1.0)
        ax.set_xlim(t[0] - step * 0.7, t[-1] + step * 0.7)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 5)))
        ax.tick_params(axis="x", rotation=40)
        ax.set_xlabel("Timestamp", fontsize=20)
        ax.set_ylabel("$p$-value (log scale)", fontsize=20)
        ax.set_title(f"({tag}) {title} Dataset", fontsize=20)
        ax.grid(True, ls="--", alpha=0.35)
        if nzero:
            ax.text(0.02, 0.10, f"ZKP $p = 0$ (below precision):\n{nzero} point(s) per setting",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=14, color="#444444")
    handles = [Line2D([], [], color=navy, lw=1.8, marker="o", ms=6, label="SciPy $p$-value")]
    handles += [Line2D([], [], color=style[c]["color"], lw=1.6, marker=style[c]["marker"], ms=10,
                       label="ZKP <" + c.replace("/", ",") + ">") for c in cfgs]
    handles += [Line2D([], [], color="#C8102E", ls="--", lw=1.6, label=f"$\\alpha = {a.alpha:g}$"),
                Patch(color="#C8102E", alpha=0.32, label="Detected (SciPy and ZKP)")]
    if any((R["p_scipy"] < a.alpha) & (R["p_zkp"] >= a.alpha)):
        handles += [Patch(color="#C8102E", alpha=0.12, label="Detected (SciPy only)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=15.5, frameon=True,
               handlelength=1.6, handletextpad=0.3, columnspacing=1.0, borderpad=0.35, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("ZKP Framework — IoT Anomaly Detection", fontsize=25)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    out = HERE / "zkp_iot_results.pdf"
    fig.savefig(out)
    print(f"plot {out}")


if __name__ == "__main__":
    main()
