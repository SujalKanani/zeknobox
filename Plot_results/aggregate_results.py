#!/usr/bin/env python
"""Collect every signed run of one test, write one-sheet Excel files and plot them.

Edit the SETTINGS block below (lines 25-34), or give the same settings on the
command line (the command line wins):
    PY=/path/to/micromamba/envs/zkpenv/bin/python
    $PY aggregate_results.py                                   # uses SETTINGS
    $PY aggregate_results.py --name f --folder F
    $PY aggregate_results.py --name welch --folder two_sample_t/Welch
    $PY aggregate_results.py --name chi2 --folder Chi2 --datasets penguins
    $PY aggregate_results.py --list-datasets                   # names you can filter on

Output in OUT_DIR (default this folder):
    <NAME>_results.xlsx   every run's results.xlsx rows stacked (scale/logrows/x_max
                          columns first, run_id last)
    <NAME>_timings.xlsx   every run's timings.xlsx rows stacked
    zkp_<NAME>_results.pdf  one 3-panel figure (p accuracy, memory, CPU); with several
                          datasets one per dataset: zkp_<NAME>_<dataset>_results.pdf

Which runs: every folder in <FOLDER>/runs with results.xlsx AND timings.xlsx (= it
was signed); unsigned runs are skipped and printed. Runs made before tails existed
have no 'tail' column; their p is two-sided, so tail = "two" is filled in.
"""
# ------------------------------- SETTINGS -----------------------------------
NAME = "chi2"            # output name: <NAME>_results.xlsx, <NAME>_timings.xlsx, zkp_<NAME>_results.pdf
FOLDER = "Chi2"          # test folder (with runs/), relative to the repository root or absolute:
#                          "Chi2", "F", "one_sample_t", "two_sample_t/Welch", "two_sample_t/Pooled"
DATASETS = []            # dataset names to keep (the 'dataset' column), e.g. ["penguins"];
#                          [] = all datasets. --list-datasets prints the names in the runs.
TAIL = "two"             # "two", "upper", "lower" or "all"
RUNS = []                # run ids (folder names in runs/) to use; [] = every signed run
PLOTS = True             # also draw the plots
OUT_DIR = ""             # "" = this folder (<root>/Plot_results)
TITLE = ""               # test name in the figure title; "" = from FOLDER (e.g. "$\\chi^2$ Test")
# -----------------------------------------------------------------------------

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent          # <root>/Plot_results
PAPER = HERE.parent                             # repository root
CFG_KEYS = [("scale_c0", "SCALE_C0"), ("scale_c1", "SCALE_C1"), ("scale_c2", "SCALE_C2"), ("x_max", "X_MAX"),
            ("logrows_c0", "LOGROWS_C0"), ("logrows_c1", "LOGROWS_C1"), ("logrows_c2", "LOGROWS_C2")]
# categorical colours in fixed order (validated reference palette) + a marker per config
# one colour + marker per scale config, in sorted config order (as in zkp_chi2_results.pdf)
COLORS = ["#f58518", "#1f4e79", "#808080", "#d1293d", "#0f7b5f", "#8e5ba6", "#2b8cbe", "#b8860b"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEST_TITLES = {"Chi2": "$\\chi^2$ Test", "F": "$F$ Test", "Welch": "Welch $t$ Test", "Pooled": "Pooled $t$ Test",
               "one_sample_t": "One-sample $t$ Test"}


def num(v):
    """'14' -> 14; 'auto' or '' stay as text."""
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return v


def args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--folder", default=FOLDER)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--tail", default=TAIL)
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--no-plots", action="store_true", default=not PLOTS)
    ap.add_argument("--out", default=OUT_DIR or str(HERE))
    ap.add_argument("--title", default=TITLE)
    ap.add_argument("--list-datasets", action="store_true", help="print the dataset names in the runs and stop")
    return ap.parse_args()


def collect(a):
    folder = Path(a.folder) if Path(a.folder).is_absolute() else PAPER / a.folder
    runs_dir = folder / "runs"
    if not runs_dir.is_dir():
        raise SystemExit(f"no runs/ folder in {folder}")
    run_dirs = [runs_dir / r for r in a.runs] if a.runs else sorted(p for p in runs_dir.iterdir() if p.is_dir())
    res, tim, keys = [], [], {}
    for d in run_dirs:
        if not (d / "results.xlsx").exists() or not (d / "timings.xlsx").exists():
            print(f"skip (not signed): {d.name}")
            continue
        s = json.loads((d / "run_config.json").read_text()).get("settings", {})
        cfg = [(k, num(s[e])) for k, e in CFG_KEYS if e in s]
        r, t = pd.read_excel(d / "results.xlsx"), pd.read_excel(d / "timings.xlsx")
        if "tail" not in r:
            r.insert(r.columns.get_loc("test") + 1 if "test" in r else 0, "tail", "two")
        if "tail" not in t:
            t["tail"] = "two"
        if a.tail != "all":
            r, t = r[r["tail"] == a.tail], t[t["tail"] == a.tail]
        if a.datasets and not a.list_datasets:
            r, t = r[r["dataset"].isin(a.datasets)], t[t["dataset"].isin(a.datasets)]
        if r.empty:
            print(f"skip (no rows for tail={a.tail} datasets={a.datasets or 'all'}): {d.name}")
            continue
        for i, (k, v) in enumerate(cfg):
            r = r.drop(columns=k, errors="ignore")
            r.insert(i, k, v)
        res.append(r.assign(run_id=d.name))
        tim.append(t.assign(run_id=d.name))
        c = dict(cfg)
        keys[d.name] = (c.get("scale_c2"), c.get("scale_c0"), d.name)
        label = "/".join(str(c.get(k, "?")) for k in ("scale_c0", "scale_c1", "scale_c2"))
        print(f"use  {label:9s} {len(r):3d} result rows, {len(t):3d} timing rows  {d.name}")
    if not res:
        raise SystemExit(f"no signed runs with matching rows in {runs_dir}")
    as_num = lambda x: x if isinstance(x, (int, float)) else 999
    rank = {k[2]: i for i, k in enumerate(sorted(keys.values(), key=lambda k: (as_num(k[0]), as_num(k[1]), k[2])))}
    order = lambda df: df.sort_values("run_id", key=lambda col: col.map(rank), kind="stable").reset_index(drop=True)
    R, T = order(pd.concat(res, ignore_index=True)), order(pd.concat(tim, ignore_index=True))
    front = [c for c in ("scale_c0", "scale_c1", "scale_c2") if c in T]
    T = T[front + [c for c in T.columns if c not in front + ["run_id"]] + ["run_id"]]
    return R, T


def config_label(df):
    return df["scale_c0"].astype(str) + "/" + df["scale_c1"].astype(str) + "/" + df["scale_c2"].astype(str)


def sample_size(df, one, two):
    """Total sample size: n (one-sample tests) or n1 + n2 (two-sample tests)."""
    if one in df:
        return df[one]
    if all(c in df for c in two):
        return df[two[0]] + df[two[1]]
    return pd.Series(range(len(df)), index=df.index)


def make_plots(R, T, out, name, title, folder):
    """One 3-panel PDF per dataset: zkp_<NAME>[_<dataset>]_results.pdf.
    (a) p-value accuracy, log-log, ZKP p = 0 drawn as open markers on a floor;
    (b) average prove RSS memory vs data size; (c) average prove CPU % vs data size
    ((b) and (c) average the C0, C1, C2 prove means of each row)."""
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    from matplotlib import font_manager
    # Times New Roman everywhere, no bold. Uses the system font if
    # present, else the copy in Plot_results/fonts (times.ttf, timesi.ttf).
    for f in sorted((HERE / "fonts").glob("*.ttf")):
        font_manager.fontManager.addfont(str(f))
    if "Times New Roman" not in {f.name for f in font_manager.fontManager.ttflist}:
        print("WARNING: Times New Roman not found; using STIX (a Times-like font)")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman",
                         "font.weight": "normal", "axes.titleweight": "normal", "figure.titleweight": "normal",
                         "font.size": 17, "xtick.labelsize": 17, "ytick.labelsize": 17,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "pdf.fonttype": 42})
    R, T = R.copy(), T.copy()
    R["config"], T["config"] = config_label(R), config_label(T)
    R["size"] = sample_size(R, "n", ("n1", "n2"))
    T["size"] = sample_size(T, "data_size", ("data_size_1", "data_size_2"))
    two = "n1" in R
    xlab = "Data size $n_1 + n_2$" if two else "Data size $n$"
    cfgs = sorted(dict.fromkeys(R["config"]), key=lambda c: tuple(int(x) if str(x).isdigit() else 999 for x in c.split("/")))
    style = {c: dict(color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)]) for i, c in enumerate(cfgs)}
    lab = lambda c: "<" + c.replace("/", ",") + ">"
    test = title or TEST_TITLES.get(Path(folder).name, Path(folder).name)

    def ptick(v, _):
        if v >= 0.1:
            return f"{v:.2f}"
        if v >= 0.01:
            return f"{v:.3f}"
        m, e = f"{v:.2e}".split("e")
        return f"{m}e{int(e)}"

    made = []
    datasets = list(R["dataset"].unique())
    for ds in datasets:
        rall = R[R["dataset"] == ds]
        r = rall[rall["verified"] == "yes"]
        t = T[T["dataset"] == ds]
        fig, axes = plt.subplots(1, 3, figsize=(16, 6.3))

        # (a) p-value accuracy
        ax = axes[0]
        pos = pd.concat([r["p_scipy"], r["p_zkp"]])
        pos = pos[pos > 0]
        floor = 10 ** (math.floor(math.log10(pos.min())) - 0.6)
        for c in cfgs:
            g = r[r["config"] == c]
            nz, z = g[g["p_zkp"] > 0], g[g["p_zkp"] <= 0]
            ax.scatter(nz["p_scipy"], nz["p_zkp"], s=120, color=style[c]["color"], marker=style[c]["marker"],
                       edgecolors="white", linewidths=0.6, zorder=3)
            ax.scatter(z["p_scipy"], [floor] * len(z), s=140, facecolors="none", edgecolors=style[c]["color"],
                       marker=style[c]["marker"], linewidths=1.6, zorder=3)
        ax.plot([floor / 10, 1], [floor / 10, 1], "k--", lw=1, zorder=1)
        lo = floor / 2.2   # room for the larger markers on the p = 0 floor
        ax.set(xscale="log", yscale="log", xlim=(lo, 1.0), ylim=(lo, 1.4))
        ax.xaxis.set_major_formatter(FuncFormatter(ptick)); ax.yaxis.set_major_formatter(FuncFormatter(ptick))
        ax.tick_params(axis="x", rotation=30)
        ax.set_xlabel("SciPy $p$-value (ground truth)", fontsize=20); ax.set_ylabel("ZKP $p$-value", fontsize=20)
        ax.set_title("P-value Accuracy (log–log)", fontsize=20)
        ax.grid(True, ls="--", alpha=0.35)
        err = r["abs_err_p"]
        ax.text(0.96, 0.12, f"Mean |error| = {err.mean():.4f}\nMax  |error| = {err.max():.4f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=17,
                bbox=dict(boxstyle="round", fc="white", ec="#aaaaaa"))

        # (b) memory and (c) CPU, averaged over C0, C1, C2
        for ax, cols, scale, ylab, ttl, steps in [
                (axes[1], [f"c{i}_prove_rss_mean_mb" for i in range(3)], 1 / 1024, "Avg prove RSS memory (GB)", "Proving Memory by Scale", (1, 2, 5, 10)),
                (axes[2], [f"c{i}_prove_cpu_pct" for i in range(3)], 1, "Avg prove CPU utilisation (%)", "Proving CPU Utilisation by Scale", (50,))]:
            if not all(c in t for c in cols):
                ax.set_visible(False)
                continue
            ys = []
            for c in cfgs:
                g = t[t["config"] == c]
                if g.empty:
                    continue
                y = (g[cols].mean(axis=1) * scale).groupby(g["size"]).mean().sort_index()
                ax.plot(y.index, y.values, lw=2, ms=8, **style[c])
                ys += list(y.values)
            # y range per test (user, 2026-12-11): fitted to this test's points, on a grid
            # (CPU every 50 %; memory the finest of 1, 2, 5, 10 GB with at most 8 steps), with
            # at least 0.1 step of room at both ends
            from matplotlib.ticker import MultipleLocator
            for step in steps:
                lo = math.floor((min(ys) - 0.1 * step) / step) * step
                hi = math.ceil((max(ys) + 0.1 * step) / step) * step
                if (hi - lo) / step <= 8:
                    break
            ax.set_ylim(max(lo, 0), hi)
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.set_xlabel(xlab, fontsize=20); ax.set_ylabel(ylab, fontsize=20)
            ax.set_title(ttl, fontsize=20)
            ax.grid(True, ls="--", alpha=0.35)
            ax.text(0.97, 0.04, "Averaged across $C_0$, $C_1$, $C_2$", transform=ax.transAxes, ha="right",
                    color="#444444", fontsize=15)

        # one flat row (user, 2026-12-11): "Input scale <C0,C1,C2>:" then the configs and the ideal line
        handles = [Line2D([], [], ls="none", label="Input scale $\\langle C_0, C_1, C_2\\rangle$:")]
        handles += [Line2D([], [], ls="none", ms=11, label=lab(c), **style[c]) for c in cfgs]
        handles += [Line2D([], [], color="k", ls="--", lw=1.2, label="Ideal ($y = x$)")]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=15.5, frameon=True,
                   handlelength=1.4, handletextpad=0.25, columnspacing=0.9, borderpad=0.35,
                   bbox_to_anchor=(0.5, 0.0))
        sub = f" — {ds}" if len(datasets) > 1 else ""
        fig.suptitle(f"ZKP Framework — Performance Results ({test}){sub}", fontsize=25)
        fig.tight_layout(rect=(0, 0.09, 1, 0.97))
        path = out / (f"zkp_{name}_{ds}_results.pdf" if len(datasets) > 1 else f"zkp_{name}_results.pdf")
        fig.savefig(path); plt.close(fig)
        made.append(path)
    return made


def main():
    a = args()
    if a.list_datasets:
        a.datasets = []
        R, _ = collect(a)
        print("\ndatasets:", ", ".join(map(str, R["dataset"].unique())))
        return
    R, T = collect(a)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f_res, f_tim = out / f"{a.name}_results.xlsx", out / f"{a.name}_timings.xlsx"
    R.to_excel(f_res, sheet_name=f"{a.name}_results"[:31], index=False)
    T.to_excel(f_tim, sheet_name=f"{a.name}_timings"[:31], index=False)
    print(f"\nwrote {f_res} ({len(R)} rows)\nwrote {f_tim} ({len(T)} rows)")
    if "verified" in R and {"scale_c0", "scale_c1", "scale_c2"} <= set(R):
        print(R.groupby(["dataset", "scale_c0", "scale_c1", "scale_c2"])["verified"].value_counts().unstack(fill_value=0).to_string())
    if not a.no_plots:
        for p in make_plots(R, T, out, a.name, a.title, a.folder):
            print(f"plot {p}")


if __name__ == "__main__":
    main()
