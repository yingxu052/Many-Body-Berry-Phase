"""Plot a complete L × W × g selection from the scan JSONL."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator,NullLocator
import numpy as np


def plot_rows(rows, output):
    if not rows:
        raise ValueError("The plot selection is empty.")
    sizes = sorted({row["L"] for row in rows})
    widths = sorted({row["disorder_width"] for row in rows})
    strengths = sorted({row["g_paper"] for row in rows})
    index = {(r["L"],r["disorder_width"],r["g_paper"]):r for r in rows}
    expected = {(l,w,g) for l in sizes for w in widths for g in strengths}
    if set(index)!=expected or len(index)!=len(rows):
        raise ValueError("Plot requires a complete grid without duplicate L, W, g combinations.")
    if len({r["steps"] for r in rows})!=1:
        raise ValueError("Plot requires the same twist step count across the selection.")

    plt.rcParams.update({
        "font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":9,
        "axes.labelsize":10,"axes.linewidth":.75,"pdf.fonttype":42,
    })
    fig,axes = plt.subplots(3,len(widths),squeeze=False,sharex=True,sharey="row",
                            figsize=(max(4.,3.55*len(widths)),5.4))
    columns = min(7,len(strengths)+2)
    legend_rows = int(np.ceil((len(strengths)+2)/columns))
    fig.subplots_adjust(left=.14 if len(widths)==1 else .126,right=.98,
                        top=.86-.034*(legend_rows-1),bottom=.105,hspace=.22,wspace=.10)
    markers = ("D","s","^","o","v","P","X","h")
    colors = ("#61717D","#126891","#66529B","#A74825","#328264","#AC781D","#BC506D","#4B415C")
    retained = {0.:0,.5:1,.8:2,1.:3}
    others = iter(range(4,4+len(strengths)))
    style = {g:(colors[i%len(colors)],markers[i%len(markers)])
             for g in strengths for i in [retained[g] if g in retained else next(others)]}
    phase_styles = ((0,(0,(5,2.4))),(1,(0,(1.5,2))))
    legend = [Line2D([],[],color=style[g][0],marker=style[g][1],mfc="white",lw=1,
                     ms=4,label=rf"$g={g:g}$") for g in strengths]
    legend.extend(Line2D([],[],color=".25",lw=1.1,ls=ls,label=label) for (_,ls),label in
                  zip(phase_styles,(r"$\theta_C$ (XYXY)",r"$\theta_R$ (XXYY)")))
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.54,.99),
               ncol=columns,frameon=False,handlelength=2.,columnspacing=1.1)

    for column,w in enumerate(widths):
        raw,top,deviation = axes[:,column]
        raw.set_title("Clean ($W=0$)" if w==0 else rf"Disorder ($W={w:g}$)",fontsize=10,pad=5)
        top.axhline(-.5,color="#337CB0",lw=.8,ls="--",zorder=1)
        deviation.set_yscale("log",nonpositive="mask")
        deviation.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
        deviation.yaxis.set_minor_locator(NullLocator())
        for g in strengths:
            color,marker = style[g]
            points = [index[l,w,g] for l in sizes]
            phases = np.array([r["projected"] for r in points])
            uncertainty = np.array([r["mc_standard_error"] for r in points])
            if not np.isfinite(phases).all() or not np.isfinite(uncertainty).all() or (uncertainty<0).any():
                raise ValueError("Phase and standard-error values must be finite and errors nonnegative.")
            for j,ls in phase_styles:
                raw.plot(sizes,phases[:,j],color=color,ls=ls,lw=1.05)
                if len(sizes)==1:
                    raw.plot(sizes,phases[:,j],color=color,marker=marker,ms=4,mfc="white")
            opts = dict(color=color,marker=marker,ms=4,mfc="white",mew=.8,
                        lw=1.05,capsize=1.7,elinewidth=.75,zorder=3)
            top.errorbar(sizes,phases[:,2],yerr=uncertainty[:,2],**opts)
            residual = 2*np.abs(phases[:,2]+.5)
            err = 2*uncertainty[:,2]
            deviation.errorbar(sizes,np.where(residual>0,residual,np.nan),
                               yerr=np.vstack((np.where(residual>err,err,0.),err)),**opts)
        deviation.set_xticks(sizes)
        deviation.set_xlim(min(sizes)-.5,max(sizes)+.5)
    axes[0,0].set_ylabel(r"$\theta_{C,R}/\pi$")
    axes[1,0].set_ylabel(r"$(\theta_C-\theta_R)/\pi$")
    axes[2,0].set_ylabel(r"$|\theta_C-\theta_R+\pi/2|/(\pi/2)$")
    fig.supxlabel(r"Torus size $L$",x=.55,y=.018)
    for ax in axes.flat:
        ax.tick_params(which="both",direction="in",top=True,right=True,length=3)
        ax.grid(axis="y",which="major",color=".91",linewidth=.45)
        ax.set_axisbelow(True)

    output = Path(output)
    if output.suffix.lower() in (".pdf",".png"):
        raise ValueError("Supply the output basename without .pdf or .png.")
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in (".png",".pdf"):
        path = Path(str(output)+suffix)
        fig.savefig(path,dpi=600,facecolor="white")
        print(f"Figure: {path}",flush=True)
    plt.close(fig)
