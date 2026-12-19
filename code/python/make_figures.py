"""Generate vector publication figures strictly from saved computation files."""
from __future__ import annotations

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterSciNotation, FixedLocator
from matplotlib.colors import BoundaryNorm, TwoSlopeNorm
import numpy as np

from model import ROOT


BLUE="#245b83"; ORANGE="#bd5a2c"; GREEN="#4c7c59"; GRAY="#666666"
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],
                     "mathtext.fontset":"dejavuserif","font.size":8.5,
                     "axes.labelsize":9,"axes.titlesize":9,"legend.fontsize":7.4,
                     "xtick.labelsize":8,"ytick.labelsize":8,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.linewidth":0.6,"lines.linewidth":1.5,
                     "savefig.facecolor":"white","pdf.fonttype":42,"ps.fonttype":42})


def load_rows(name):
    with (ROOT/"results"/name).open() as f:
        return list(csv.DictReader(f))


def save(fig,name):
    (ROOT/"results/figure_previews").mkdir(parents=True,exist_ok=True)
    (ROOT/"paper/figures").mkdir(parents=True,exist_ok=True)
    fig.savefig(ROOT/"paper/figures"/(name+".pdf"),bbox_inches="tight")
    fig.savefig(ROOT/"results/figure_previews"/(name+".png"),dpi=250,bbox_inches="tight")
    plt.close(fig)


def main():
    summary=json.loads((ROOT/"results/summary.json").read_text())
    p=summary["parameters"]
    fig,axes=plt.subplots(1,2,figsize=(6.7,2.95),layout="constrained")
    data=np.load(ROOT/"results/walk_distributions.npz")
    ax=axes[0]
    n=data["n"][:11]
    ax.axvspan(-0.45, 1.45, color=BLUE, alpha=.09, lw=0)
    ax.set_xlim(-.45, 10.3)
    ax.plot(n,data["infinite"][:11],"o-",color=BLUE,ms=4,label="Half-line target")
    ax.plot(n,data["d4"][:11],"s--",color=ORANGE,ms=3.3,label="$d=4$")
    ax.plot(n,data["d8"][:11],"^:",color=GREEN,ms=3.5,label="$d=8$")
    ax.set(xlabel="Output mode $n$",ylabel="Ideal measurement probability",xticks=[0,2,4,6,8,10],
           title="(a) The same walk, different truncations")
    ax.legend(frameon=False,loc="upper right")
    ax.grid(axis="y",alpha=.16)
    rows = [r for r in load_rows("walk_precision.csv") if int(r["u"]) == 2]
    ax = axes[1]
    d = np.array([int(row["dimension"]) for row in rows])
    for key, label, colour, style in [
        ("uniform", "All effects", BLUE, "-"),
        ("event", "First two modes", ORANGE, "--"),
        ("error", "Actual bias", GREEN, "o")
    ]:
        values = np.array([float(row[key]) for row in rows])
        ax.semilogy(d, values, style, color=colour, label=label, ms=3.6, mfc="none")
    threshold = p["task"]["epsilon"]-p["task"]["static_bias"]
    ax.axhline(threshold, color=GRAY, ls=":", lw=1.1, label="Error budget")
    ax.set(xlabel="Encoding dimension $d$", ylabel="Probability error",
           xlim=(1.7, 20.3), xticks=[2, 5, 8, 11, 14, 17, 20], ylim=(1e-15, 2),
           title="(b) Truncation bounds and event bias")
    ax.legend(loc="lower left", bbox_to_anchor=(.025,.045), frameon=False,
              fontsize=6.5, handlelength=1.45, handletextpad=.45,
              labelspacing=.4, borderaxespad=0, borderpad=.15)
    ax.grid(alpha=.16)
    save(fig,"fig1_benchmark")

    law=load_rows("calibration_law.csv");check=load_rows("calibration_checks.csv")
    s=np.array([float(r["s"]) for r in law]);x=np.array([float(r["x"]) for r in law]);g=np.array([float(r["g"]) for r in law])
    fig,axes=plt.subplots(1,2,figsize=(6.7,2.8),layout="constrained")
    ax=axes[0];ax.semilogx(s,x,color=BLUE,label="Closed-form optimum")
    chosen=check[::7]
    ax.semilogx([float(r["s"]) for r in chosen],[float(r["numerical_x"]) for r in chosen],
                "o",ms=3.8,mfc="none",color=ORANGE,label="Independent minimisation")
    ax.axhline(1/3,color=GRAY,ls="--",lw=.9,label="$1/3$ drift-budget limit")
    ax.set(xlabel=r"Calibration–drift parameter $s=cq/E$",ylabel=r"Optimal drift fraction $x_\star$",
           title="(a) Optimal allocation of the error budget",ylim=(0,.36),xlim=(1e-8,1e5))
    # Keep the legend inside this panel, below the horizontal limit and to
    # the left of the rising curve. Its complete bounding box is data-free.
    ax.legend(loc="upper left",bbox_to_anchor=(.02,.84),frameon=False,
              fontsize=6.6,handlelength=1.6,handletextpad=.5,labelspacing=.4,
              borderaxespad=0,borderpad=.15)
    ax.grid(alpha=.16)
    ax=axes[1];ax.loglog(s,g,color=BLUE,label=r"$g(s)$")
    small=s[s<1e-2];large=s[s>5]
    ax.loglog(small,1+2*np.sqrt(2*small),"--",color=GREEN,lw=1,label=r"$1+2\sqrt{2s}$")
    ax.loglog(large,27*large/4,":",color=ORANGE,lw=1.4,label=r"$27s/4$")
    ax.set(xlabel=r"Calibration–drift parameter $s$",ylabel="Optimised sampling-cost multiplier",
           title="(b) Sampling cost penalty",xlim=(1e-8,1e5),ylim=(.8,1e6))
    ax.legend(frameon=False,loc="upper left");ax.grid(alpha=.16)
    save(fig,"fig2_calibration")

    rows=load_rows("dimension_sweep.csv")
    fig,axes=plt.subplots(1,2,figsize=(6.7,2.5),layout="constrained")
    for objective,ax in zip(["time","energy"],axes):
        plotted_minimum=np.inf
        for a,label,col,ls,marker in [("spatial","Spatial reference",BLUE,"-","o"),
                                      ("temporal","Chain-loop reference",ORANGE,"--","s")]:
            part=[r for r in rows if r["architecture"]==a and 7<=int(r["dimension"])<=28]
            ds=np.array([int(r["dimension"]) for r in part]);cost=np.array([float(r[objective]) for r in part])
            feasible=np.isfinite(cost)
            plotted_minimum=min(plotted_minimum,float(np.min(cost[feasible])))
            ax.plot(ds[feasible],cost[feasible],ls,color=col,label=label)
            opt=summary["optima"][a][objective]
            ax.plot(opt["dimension"],opt["relaxed_cost"],marker,color=col,ms=5)
            # Put colour-matched optimum labels above the curves. Axes
            # coordinates keep both labels clear of the ticks and other text.
            label_positions={"time":{"spatial":(.16,.60),"temporal":(.07,.40)},
                             "energy":{"spatial":(.16,.69),"temporal":(.07,.46)}}
            ax.annotate(rf"$d_\star={opt['dimension']}$",(opt["dimension"],opt["relaxed_cost"]),
                        xytext=label_positions[objective][a],textcoords="axes fraction",
                        color=col,fontsize=7.5,ha="left",va="bottom")
        if objective=="time":
            ax.set(title="(a) Relaxed time per certified answer",ylabel=r"$T_{\rm rel}/\Delta_0$")
        else:
            ax.set(title="(b) Relaxed energy per certified answer",ylabel=r"$\mathcal{E}_{\rm rel}/(P_0\Delta_0)$")
        ax.set(xlabel="Encoding dimension $d$",yscale="log",xlim=(7.5,28),xticks=[8,12,16,20,24,28])
        ax.set_ylim(bottom=.65*plotted_minimum)
        if objective=="time":
            ax.yaxis.set_major_locator(FixedLocator([2e4, 5e4, 1e5, 2e5]))
        else:
            ax.yaxis.set_major_locator(FixedLocator([5e4, 1e5, 5e5, 1e6]))
        ax.yaxis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(100,100)))
        ax.grid(alpha=.16);ax.legend(frameon=False,loc="upper left",fontsize=7)
    save(fig,"fig3_dimension_costs")

    maps=np.load(ROOT/"results/phase_maps.npz")
    fig,axes=plt.subplots(2,2,figsize=(6.7,5.05),layout="constrained")
    u,l=maps["walk_times"],maps["losses"]
    ax=axes[0,0]
    values=maps["optimal_dimension"]
    levels=np.arange(values.min()-.5,values.max()+1.5)
    cmap=plt.get_cmap("viridis",len(levels)-1)
    im=ax.pcolormesh(u,l,values,shading="nearest",cmap=cmap,norm=BoundaryNorm(levels,cmap.N),rasterized=True)
    ax.set(title="(a) Joint time-optimal dimension",xlabel="Walk time $u$",ylabel="Spatial layer loss (dB)")
    fig.colorbar(im,ax=ax,label=r"$d_\star$",ticks=np.arange(values.min(),values.max()+1,2),shrink=.92)
    for ax,field,title,label in [(axes[0,1],"time_ratio","(b) Time preference",r"$\log_{10}(T_{\rm T}/T_{\rm S})$"),
                                  (axes[1,0],"energy_ratio","(c) Energy preference",r"$\log_{10}(\mathcal{E}_{\rm T}/\mathcal{E}_{\rm S})$")]:
        z=np.log10(maps[field]);lim=max(.3,float(np.max(np.abs(z))))
        im=ax.pcolormesh(u,l,z,shading="nearest",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),rasterized=True)
        if z.min()<0<z.max():ax.contour(u,l,z,levels=[0],colors="black",linewidths=.9)
        ax.set(title=title,xlabel="Walk time $u$",ylabel="Spatial layer loss (dB)")
        fig.colorbar(im,ax=ax,label=label,shrink=.92)
    ax=axes[1,1];q,chi=maps["drift"],maps["dynamic_cost"]
    z=np.log10(maps["robustness_ratio"]);lim=max(.3,float(np.max(np.abs(z))))
    im=ax.pcolormesh(q,chi,z,shading="nearest",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),rasterized=True)
    if z.min()<0<z.max():ax.contour(q,chi,z,levels=[0],colors="black",linewidths=.9)
    ax.contour(q,chi,z,levels=[-np.log10(1.05),np.log10(1.05)],colors="#6d6576",linestyles="--",linewidths=.72)
    ax.plot(p["common"]["drift_per_layer"],p["temporal"]["dynamic_setting_cost"],"o",ms=3.5,color="black",mfc="white")
    ax.set(title="(d) Calibration-model sensitivity",xlabel=r"Per-layer drift $q_0\Delta_0$",
           ylabel=r"Dynamic verification cost $\chi$",xscale="log")
    fig.colorbar(im,ax=ax,label=r"$\log_{10}(T_{\rm T}/T_{\rm S})$",shrink=.92)
    save(fig,"fig4_phase_maps")

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.65), layout="constrained")
    values = maps["event_optimal_dimension"]
    levels = np.arange(values.min()-.5, values.max()+1.5)
    cmap = plt.get_cmap("viridis", len(levels)-1)
    ax = axes[0]
    im = ax.pcolormesh(u, l, values, shading="nearest", cmap=cmap,
                       norm=BoundaryNorm(levels, cmap.N), rasterized=True)
    ax.set(title="(a) Event-specific time optimum", xlabel="Walk time $u$",
           ylabel="Spatial layer loss (dB)")
    fig.colorbar(im, ax=ax, label=r"$d_\star$", ticks=np.unique(values), shrink=.94)

    ax = axes[1]
    loss_index = np.flatnonzero(np.isclose(l, p["spatial"]["loss_db_per_layer"]))[0]
    ax.axhline(1, color=GRAY, ls=":", lw=1)
    ax.plot(u, maps["time_ratio"][loss_index], color=BLUE, label="All effects")
    ax.plot(u, maps["event_time_ratio"][loss_index], color=ORANGE, ls="--",
            label="First two modes")
    ax.set(xlabel="Walk time $u$", ylabel=r"Time ratio $T_{\rm T}/T_{\rm S}$",
           xlim=(u[0], u[-1]), ylim=(.74, 1.26),
           title=r"(b) Time ranking at $\ell_{\rm S}=0.12$ dB")
    ax.grid(alpha=.16)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    save(fig, "fig5_event_comparison")
    print("Generated five PDF figures and five PNG previews from saved results.")


if __name__=="__main__":main()
