"""Render the numerical revision from the saved protocol and complete trajectories."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
FAMILIES = [("pareto", "Radial Pareto"), ("student_t", "Student-$t$"),
            ("skew_pareto", "Asymmetric Pareto")]
COLORS = ["#0072B2", "#D55E00", "#009E73"]
P_COLORS = ["#0072B2", "#CC79A7", "#009E73", "#E69F00", "#D55E00"]


def read_csv(name):
    with (OUTPUT / f"{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, name, *, output_dir=FIGURES):
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def quantile_bar(ax, x, rows, *, color, label, marker="o"):
    q25, med, q75 = np.array(
        [[float(row[k]) for row in rows] for k in ("final_q25", "final_median", "final_q75")]
    )
    ax.errorbar(x, med, yerr=[med-q25, q75-med], fmt=marker+"-", capsize=2.5,
                lw=1.1, ms=4, color=color, label=label)


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .19, "pdf.fonttype": 42})
    summary = {(r["group"], r["method"]): r for r in read_csv("summary")}
    budgets = {(r["group"], r["method"], int(r["communication_budget"])): r
               for r in read_csv("communication_budgets")}
    certificate = {r["group"]: r for r in read_csv("high_probability")}

    fig, axs = plt.subplots(1, 3, figsize=(9.8, 2.9), sharey=True, layout="constrained")
    for ax, (family, title) in zip(axs, FAMILIES):
        for nu, tag, color in zip([1.5, 1.7, 3], [f"tail_{family}_nu1.5", f"common_{family}_sigma24",
                                                  f"tail_{family}_nu3"], COLORS):
            with np.load(OUTPUT / "raw" / f"{tag}.npz") as rows:
                t = rows["iterations"]
                idx = np.unique(np.geomspace(1, len(t), 350).astype(int)-1)
                lo, med, hi = np.quantile(rows["residual"][0], [.25, .5, .75], axis=0)
            ax.plot(t[idx], med[idx], color=color, label=rf"$\nu={nu:g}$")
            ax.fill_between(t[idx], lo[idx], hi[idx], color=color, alpha=.10)
        ax.set(title=title, xlabel="Local iterations", xscale="log")
    axs[0].set_ylabel(r"Running residual $\mathcal{R}_t$")
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "01_noise_distributions")

    fig, axs = plt.subplots(2, 3, figsize=(9.8, 5.1), sharex=True, sharey=True, layout="constrained")
    for col, (family, title) in enumerate(FAMILIES):
        for row, schedule_label in enumerate(("Common exponents", "$p$-dependent exponents")):
            ax = axs[row,col]
            for p, color in zip([1.2,1.4,1.6,1.8,2.0], P_COLORS):
                tag = f"schedule_{family}_p{p:.1f}"
                with np.load(OUTPUT/"raw"/f"{tag}.npz") as data:
                    t = data["iterations"]
                    idx = np.unique(np.geomspace(1,len(t),450).astype(int)-1)
                    lo,med,hi = np.quantile(data["residual"][row],[.25,.5,.75],axis=0)
                linestyle = "--" if p in (1.4,1.8) else "-"
                ax.plot(t[idx],med[idx],color=color,label=f"$p={p:.1f}$",lw=1.25,ls=linestyle)
                ax.fill_between(t[idx],lo[idx],hi[idx],color=color,alpha=.065)
            ax.set(title=f"{title} · {schedule_label}",xscale="log")
    for ax in axs[:,0]:
        ax.set_ylabel(r"Running residual $\mathcal{R}_t$")
    for ax in axs[1,:]:
        ax.set_xlabel("Local iterations")
    axs[1,0].legend(frameon=False, ncols=2, fontsize=7.5, loc="lower left")
    save(fig, "02_p_comparison")

    fig, axs = plt.subplots(2, 3, figsize=(9.8, 4.9), sharex=True, layout="constrained")
    scales = [2.4,24,240]
    for col, (family, title) in enumerate(FAMILIES):
        for method, color, label in [("clipped_P10",COLORS[0],"Clipped"),("unclipped_P10",COLORS[1],"Unclipped")]:
            result = [summary[(f"common_{family}_sigma{s:g}",method)] for s in scales]
            for i, key in enumerate(["final_median","final_q95"]):
                axs[i,col].plot(scales,[float(r[key]) for r in result],color=color,marker="o",label=label)
        axs[0,col].set_title(title)
        for ax in axs[:,col]:
            ax.set(xscale="log",yscale="log",xticks=scales)
            ax.set_xticklabels(["2.4","24","240"])
        axs[1,col].set_xlabel(r"Moment scale $\sigma$")
    axs[0,0].set_ylabel("Terminal median")
    axs[1,0].set_ylabel("Terminal 95th percentile")
    axs[0,0].legend(frameon=False,fontsize=8)
    save(fig, "03_clipping_ablation")

    fig, axs = plt.subplots(1, 3, figsize=(9, 2.7), layout="constrained")
    for family_id, (family, title) in enumerate(FAMILIES):
        group = f"common_{family}_sigma24"
        for ax, (title_x, x, names) in zip(axs, [
            ("Communication period $P$", [1, 5, 10, 20],
             ["clipped_P1", "clipped_P5", "clipped_P10", "clipped_P20"]),
            ("Threshold multiplier $c$", [.5, 1, 2], ["clip_half", "clipped_P10", "clip_double"]),
            ("Heterogeneity multiplier $h$", [0, 1, 2],
             ["homogeneous", "clipped_P10", "heterogeneity_double"]),
        ]):
            quantile_bar(ax, x, [summary[(group,name)] for name in names],
                         color=COLORS[family_id], label=title, marker="os^"[family_id])
            ax.set(xlabel=title_x, ylabel=r"Final residual $\mathcal{R}_{5000}$", xticks=x)
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "04_sensitivity")

    fig, axs = plt.subplots(1, 2, figsize=(8.1, 2.9), layout="constrained")
    names = ["clipped_P20", "clipped_P10", "clipped_P5", "clipped_P1"]
    for idx, (family, label) in enumerate(FAMILIES):
        group = f"common_{family}_sigma24"
        quantile_bar(axs[0], [250, 500, 1000, 5000],
                     [summary[(group,name)] for name in names],
                     color=COLORS[idx], label=label, marker="os^"[idx])
        vals = [budgets[(group,name,250)] for name in reversed(names)]
        axs[1].plot([int(row["oracle_queries"]) for row in vals],
                    [float(row["residual_median"]) for row in vals],
                    marker="os^"[idx], color=COLORS[idx], label=label)
    axs[0].set(title="60,000 queries", xscale="log", xlabel="Communication rounds",
               ylabel="Final median and interquartile range")
    axs[1].set(title="250 communication rounds", xscale="log", xlabel="Total stochastic gradient queries",
               ylabel="Final median residual")
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "04_communication_budgets")

    fig, axs = plt.subplots(1,3,figsize=(9.8,3.1),sharey=True,layout="constrained")
    choices = [("clipped_mean","Clipped\nmean"),("unclipped_mean","Unclipped\nmean"),
               ("coordinate_MOM","Median\nof means")]
    for ax, (family,title) in zip(axs,FAMILIES):
        rows = [summary[(f"robust_{family}",method)] for method,_ in choices]
        q25,med,q75,q95 = np.array([[float(r[k]) for r in rows] for k in
                                  ("final_q25","final_median","final_q75","final_q95")])
        ax.errorbar(range(3),med,yerr=[med-q25,q75-med],fmt="o",color=COLORS[0],
                    capsize=3,label="Median and IQR")
        ax.scatter(range(3),q95,marker="D",facecolors="white",edgecolors=COLORS[1],
                   label="95th percentile")
        ax.set(title=title,xticks=range(3),xticklabels=[label for _,label in choices])
    axs[0].set_ylabel(r"Final residual $\mathcal{R}_{1000}$")
    axs[1].legend(frameon=False,fontsize=8)
    save(fig,"05_robust_baselines")

    fig, axs = plt.subplots(1, 2, figsize=(8.3, 3.1), layout="constrained")
    for index, (family, title) in enumerate(FAMILIES):
        tag = f"certified_{family}"
        with np.load(OUTPUT / "raw" / f"{tag}.npz") as data:
            t = data["iterations"]
            idx = np.unique(np.geomspace(1,len(t),450).astype(int)-1)
            median,q95 = np.quantile(data["residual"][0],[.5,.95],axis=0)
        ax = axs[0]
        ax.semilogx(t[idx],median[idx],color=COLORS[index],label=f"{title} median")
        ax.semilogx(t[idx],q95[idx],"--",color=COLORS[index],label=f"{title} 95th pct.")
        ci = certificate[tag]
        rate = 100*float(ci["empirical_crossing_rate"])
        upper = 100*float(ci["crossing_one_sided_95_upper"])
        axs[1].errorbar([index],[rate],yerr=[[0.],[upper-rate]],fmt="o",
                        color=COLORS[index],capsize=4)
        axs[1].annotate(f'{ci["crossings_any_t"]}/{ci["trials"]}',(index,rate),
                        xytext=(7,5),textcoords="offset points")
    axs[0].set(xlabel="Local iterations",ylabel="Running residual",title="Residual trajectories")
    axs[0].legend(frameon=False,fontsize=7.5)
    axs[1].set(xticks=[0,1,2],xticklabels=[label for _,label in FAMILIES],xlim=(-.3,2.35),
               ylim=(-.04,.8),ylabel="Any-time crossing rate (%)",title="One-sided 95% upper limits")
    save(fig, "06_crossing_statistics")

if __name__ == "__main__":
    main()
