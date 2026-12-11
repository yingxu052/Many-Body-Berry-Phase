"""Render the independently calculated values in fig2_data.csv."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parent
data=np.genfromtxt(ROOT/'fig2_data.csv',names=True,delimiter=',')
m,d,c,_,theta,_,_=[data[n] for n in data.dtype.names]
colors=['#287a9c','#d38c42','#9b4862']
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(9.25,4.2),sharey=True,gridspec_kw={'width_ratios':[1.42,1]})
for ax,limits,title in zip(axes,[(-5,-2),(-4.16,-3.84)],['Full parameter range','Near the gap closing']):
    for val,mk in enumerate(['o','s','^']):
        for phase,color in zip([0,np.nan,.5],colors):
            ok=np.isclose(c,val)&(np.isclose(theta,phase) if np.isfinite(phase) else np.isnan(theta))
            ax.scatter(m[ok],d[ok],s=9,marker=mk,color=color,lw=0,clip_on=True)
    close=np.isnan(c)
    ax.scatter(m[close],d[close],marker='x',s=15,c='#242933',lw=.85,zorder=4)
    for sign in [-1,1]:
        ax.plot([-4,-4+sign*.125],[0,.25],c='#222b33',lw=.95,zorder=3)
    ax.set(xlim=limits,ylim=(-.004,.254),xlabel=r'$m/t$',title=title)
    ax.tick_params(length=3)
axes[0].set_ylabel(r'$\Delta/t$')
axes[0].set_xticks([-5,-4.5,-4,-3.5,-3,-2.5,-2])
axes[1].set_xticks([-4.15,-4.10,-4.05,-4,-3.95,-3.9,-3.85])
axes[1].tick_params(axis='x',labelrotation=30)
shapes=[Line2D([],[],ls='',marker=mk,ms=5,c='0.3',label=fr'$\nu_M={i}$') for i,mk in enumerate(['o','s','^'])]
shapes.append(Line2D([],[],ls='',marker='x',ms=5,c='0.2',label='Gap closing'))
phases=[Patch(fc=col,label=label) for col,label in zip(colors,[r'$\theta_{\rm BP}=0$','Parity crossing',r'$\theta_{\rm BP}=\pi/2$'])]
fig.legend(handles=shapes,loc='lower center',bbox_to_anchor=(.5,.081),ncol=4,frameon=False)
fig.legend(handles=phases,loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False)
fig.subplots_adjust(bottom=.32,top=.91,left=.085,right=.978,wspace=.17)
fig.savefig(ROOT/'fig2_recomputed.pdf')
