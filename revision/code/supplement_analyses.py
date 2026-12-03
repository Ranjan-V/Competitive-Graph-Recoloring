from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from revision_experiments import ROOT,harmonic
out=ROOT/'derived';d=pd.read_csv(out/'original_enriched.csv');d['full_NE_baseline']=d.n*d.initial_potential
d[d.high_palette].assign(B_high=lambda g:[n/2*harmonic(phi) for n,phi in zip(g.n,g.initial_potential)]).to_csv(out/'high_palette_frozen.csv',index=False)
d.groupby('family')[['full_NE_baseline','B_trivial','B_gain','B_combined']].mean().to_csv(out/'full_NE_baseline.csv')
t=pd.read_csv(ROOT/'data'/'tail.csv');plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
groups=list(t.groupby(['family','schedule']))
labels={'uniform':'Uniform','degree':'Degree + 1','inverse':'Inverse degree','weight':'Weight + 1'}
for part,label in enumerate(['A','B']):
    fig,axs=plt.subplots(3,2,figsize=(7.2,6.3),layout='constrained')
    for ax,((fam,sched),g) in zip(axs.flat,groups[part*6:(part+1)*6]):
        ts=np.arange(0,int(g.tau_H.max())+1); surv=np.array([(g.tau_H>x).mean() for x in ts]);z=g.iloc[0]
        ax.step(ts,surv,where='post',label='Empirical'); ax.plot(ts,np.minimum(1,z.X0*(1-z.p_star)**ts),'--',label='Analytical');ax.set(title=f'{fam.upper()} / {labels[sched]}',xlabel='Attempted activations',ylabel='Survival');ax.legend(fontsize=8)
    fig.savefig(out/f'Supplement_Tails_{label}.pdf');plt.close(fig)
for metric in ['threshold_activation_count','time_per_vertex','relaxation_bound','B_combined','ratio_B_combined','density']:
    fig,axs=plt.subplots(1,3,figsize=(7.2,2.8));tabs=[d[(d.family==f)&(d.k_colors==4)].groupby(['n','average_degree'])[metric].mean().unstack() for f in ['er','ba','ws']];vmax=max(x.max().max() for x in tabs)
    for panel,(ax,f,tab) in enumerate(zip(axs,['er','ba','ws'],tabs)):
        im=ax.imshow(tab,vmin=0,vmax=vmax,aspect='auto');ax.set(title=f'({chr(97+panel)}) {f.upper()}',xticks=range(4),xticklabels=[int(v) for v in tab.columns],yticks=range(4),yticklabels=tab.index,xlabel='Target degree',ylabel='n')
        bar=fig.colorbar(im,ax=ax,fraction=.046,pad=.04);bar.ax.tick_params(labelsize=8)
    title={'threshold_activation_count':'Threshold time','time_per_vertex':'Time per vertex','relaxation_bound':'Original expectation certificate','B_combined':'Combined expectation certificate','ratio_B_combined':'Normalized threshold time','density':'Realized density'}[metric]
    fig.suptitle(title+' (k=4)');fig.tight_layout();fig.savefig(out/('Heatmap_'+metric+'.pdf'));plt.close(fig)
e=pd.read_csv(ROOT/'data'/'exact.csv');e=e[e.OPT_cut>0];e['quality']=e.cut/e.OPT_cut;e['gap']=e.OPT_cut-e.cut;e[e.equilibrium|e.threshold].to_csv(out/'exact_quality.csv',index=False)
a=pd.read_csv(ROOT/'data'/'algorithm.csv');a['cut_fraction']=a.cut/a.m;a.groupby(['family','mode'])[['cut_fraction','cut','final_phi','elapsed','attempts','accepted','evaluations']].mean().to_csv(out/'algorithm_quality_work.csv')
print('supplement derived outputs complete')
