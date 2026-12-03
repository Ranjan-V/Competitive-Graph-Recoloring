"""Derived tables and figures, never modifies frozen observations."""
from pathlib import Path
import math,json,itertools
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta
from revision_experiments import ROOT,harmonic

OUT=ROOT/'derived'; OUT.mkdir(exist_ok=True); rng=np.random.default_rng(20261203)
COLORS={'er':'#0072B2','ba':'#D55E00','ws':'#009E73'}
plt.rcParams.update({'font.size':11,'axes.labelsize':11,'legend.fontsize':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})

def ci(values):
    a=np.array(values,dtype=float); samples=rng.choice(a,size=(10000,len(a)),replace=True).mean(axis=1)
    return np.quantile(samples,[.025,.975])

def original():
    d=pd.read_csv(ROOT/'original'/'relaxation_replay.csv'); base=pd.read_csv(ROOT/'original'/'parameter_results.csv')
    assert len(d)==len(base)==9600
    assert d[base.columns].astype(str).equals(base.astype(str))
    d['B_gain']=[n*harmonic(x) for n,x in zip(d.n,d.excess_x0)]
    d['B_trivial']=d.n*d.excess_x0;d['B_combined']=np.minimum(d.relaxation_bound,d.B_gain)
    expected=[n*w*math.fsum(1/(2*r-e) for r in range(1,x+1)) for n,w,e,x in zip(d.n,d.weight_w,d.parity_epsilon,d.excess_x0)]
    assert np.allclose(d.relaxation_bound,expected,rtol=1e-10,atol=1e-8)
    for col in ['relaxation_bound','B_gain','B_combined','B_trivial']:
        d['ratio_'+col]=np.divide(d.threshold_activation_count,d[col],out=np.zeros(len(d)),where=d[col].to_numpy()>0)
    d['density']=d.m*2/(d.n*(d.n-1));d['time_per_vertex']=d.threshold_activation_count/d.n
    d.to_csv(OUT/'original_enriched.csv',index=False)
    summary=[]
    for f,g in d.groupby('family'):
        pos=g.excess_x0>0
        for col in ['relaxation_bound','B_gain','B_combined','B_trivial']:
            q=g[col].quantile([.25,.5,.75,.95,.99]);summary.append(dict(family=f,certificate=col,mean=g[col].mean(),q25=q[.25],median=q[.5],q75=q[.75],q95=q[.95],q99=q[.99],mean_tau=g.threshold_activation_count.mean(),fraction_improved=float((g[col]<g.relaxation_bound-1e-8).mean()),improved_positive=float((g.loc[pos,col]<g.loc[pos,'relaxation_bound']-1e-8).mean()),mean_ratio=g['ratio_'+col].mean(),mean_ratio_excluding_zero=g.loc[pos,'ratio_'+col].mean(),mean_factor=float((g.loc[pos,'relaxation_bound']/g.loc[pos,col]).mean())))
    pd.DataFrame(summary).to_csv(OUT/'certificate_summary.csv',index=False)
    save=dict(rows=len(d),zero=int((d.excess_x0==0).sum()),old_ratio=float(d.ratio_relaxation_bound.mean()),old_ratio_exclude=float(d.loc[d.excess_x0>0,'ratio_relaxation_bound'].mean()),new_ratio=float(d.ratio_B_combined.mean()),new_ratio_exclude=float(d.loc[d.excess_x0>0,'ratio_B_combined'].mean()),mean_tau=float(d.threshold_activation_count.mean()),mean_old=float(d.relaxation_bound.mean()),mean_gain=float(d.B_gain.mean()),mean_combined=float(d.B_combined.mean()))
    (OUT/'original_summary.json').write_text(json.dumps(save,indent=2))
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.8),layout='constrained'); labs=['Observed','Original','Elementary','Gain','Combined']
    for i,f in enumerate(COLORS):
        g=d[d.family==f]; vals=[g.threshold_activation_count.mean(),g.relaxation_bound.mean(),g.B_trivial.mean(),g.B_gain.mean(),g.B_combined.mean()];axs[0].plot(range(5),vals,'o-',label=f.upper(),color=COLORS[f])
        for col,style in [('ratio_relaxation_bound','--'),('ratio_B_combined','-')]:
            gg=g.groupby('k_colors')[col].mean();axs[1].plot(gg.index,gg.values,style+'o',color=COLORS[f],label=f'{f.upper()} {"original" if "relaxation" in col else "combined"}')
    axs[0].set(xticks=range(5),xticklabels=labs,yscale='log',ylabel='Mean attempted activations');axs[0].tick_params(axis='x',rotation=30);axs[0].legend();axs[0].set_title('(a) Mean time and certificates');axs[1].set(xlabel='Palette size',ylabel='Mean time / certificate');axs[1].set_title('(b) Normalized trajectory time');axs[1].legend(fontsize=9);fig.savefig(OUT/'Figure_1.pdf');plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(7.2,7),layout='constrained');slices=[('n',lambda g:g[(g.k_colors==4)&(g.average_degree==8)]),('k_colors',lambda g:g[(g.n==400)&(g.average_degree==8)]),('average_degree',lambda g:g[(g.n==400)&(g.k_colors==4)])]; cells=[]
    for ax,(x,select) in zip(axs,slices):
        for f in COLORS:
            g=select(d[d.family==f]); xs=[];ys=[];los=[];his=[]
            for v,h in g.groupby(x):
                lo,hi=ci(h.threshold_activation_count);mean=h.threshold_activation_count.mean();xs.append(v);ys.append(mean);los.append(mean-lo);his.append(hi-mean);cells.append(dict(panel=x,family=f,value=v,n_runs=len(h),mean_tau=mean,ci_low=lo,ci_high=hi))
            ax.errorbar(xs,ys,yerr=[los,his],label=f.upper(),color=COLORS[f],marker='o',capsize=3)
        ax.set(xlabel={'n':'(a) n (k=4, target degree=8)','k_colors':'(b) k (n=400, target degree=8)','average_degree':'(c) Target degree (n=400, k=4)'}[x],ylabel='Threshold activations');ax.legend(ncol=3)
    fig.savefig(OUT/'Figure_2.pdf');plt.close(fig);pd.DataFrame(cells).to_csv(OUT/'controlled_slices.csv',index=False)
    metrics=['threshold_activation_count','time_per_vertex','relaxation_bound','B_combined','ratio_B_combined','density']
    fig,axs=plt.subplots(len(metrics),3,figsize=(10,15))
    for row,metric in enumerate(metrics):
        groups=[d[(d.family==f)&(d.k_colors==4)].groupby(['n','average_degree'])[metric].mean().unstack() for f in COLORS];vmax=max(g.max().max() for g in groups)
        for ax,(f,tab) in zip(axs[row],zip(COLORS,groups)):
            im=ax.imshow(tab.values,aspect='auto',vmin=0,vmax=vmax,cmap='viridis');ax.set(xticks=range(4),xticklabels=tab.columns,yticks=range(4),yticklabels=tab.index,title=f'{f.upper()} {metric}',xlabel='Target degree',ylabel='n');fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(OUT/'Supplement_Heatmaps.pdf');plt.close(fig)
    d[(d.k_colors==4)&(((d.n==100)&(d.average_degree==4))|((d.n==200)&(d.average_degree==8))|((d.n==400)&(d.average_degree==16)))].groupby(['family','n','average_degree'])[['density','realized_average_degree','threshold_activation_count','time_per_vertex','B_gain','B_combined']].mean().to_csv(OUT/'similar_density.csv')
    ws=d[d.family=='ws'];ws.groupby(['n','average_degree','k_colors'])[['initial_potential','threshold_h','excess_x0','weight_w','threshold_activation_count','relaxation_bound','B_gain','B_combined','recolor_steps','activation_count','ratio_relaxation_bound','ratio_B_combined']].mean().to_csv(OUT/'WS_decomposition.csv')
    d.groupby(['family','n','k_colors','average_degree'])[['relaxation_bound','B_gain','B_trivial','B_combined','threshold_activation_count']].mean().to_csv(OUT/'certificate_cells.csv')

def new_results():
    summaries={}
    for kind in ['scheduler','tail','matched_a','matched_b','algorithm']:
        p=ROOT/'data'/f'{kind}.csv'
        if not p.exists():continue
        d=pd.read_csv(p);summaries[kind]=dict(rows=len(d),censored=int(d.censored.sum()))
        keys={'scheduler':['family','schedule'],'tail':['family','schedule'],'matched_a':['n','k','variant'],'matched_b':['n','k','variant'],'algorithm':['family','mode']}[kind]
        cols=[x for x in ['tau_H','tau_NE','B_old','B_gain','B_combined','cut','final_phi','elapsed','degree_variance','clustering','assortativity','components','X0','W','H'] if x in d]
        d.groupby(keys)[cols].mean().to_csv(OUT/f'{kind}_summary.csv')
        if kind in ['matched_a','matched_b','scheduler']:
            groupkeys=keys+(['n'] if kind=='scheduler' else [])+['graph']
            graphmeans=d.groupby(groupkeys)[cols].mean().reset_index();graphmeans.to_csv(OUT/f'{kind}_graph_means.csv',index=False)
            rows=[]
            for key,g in graphmeans.groupby(keys):
                lo,hi=ci(g.tau_H);rows.append(dict(zip(keys,key))|dict(mean_tau=float(g.tau_H.mean()),ci_low=lo,ci_high=hi,independent_graphs=len(g)))
            pd.DataFrame(rows).to_csv(OUT/f'{kind}_cluster_intervals.csv',index=False)
        if kind=='tail':
            rows=[]
            for (fam,sched),g in d.groupby(['family','schedule']):
                z=g.iloc[0]; X=int(z.X0);star=z.p_star;lam=z.lambda_;eps=int(z.epsilon)
                for delta in [.1,.05,.01]:
                    new=math.ceil(math.log(X/delta)/(-math.log1p(-star))); old=sum(math.ceil(math.log(X/delta)/min(1,lam*(2*r-eps))) for r in range(1,X+1));markov=math.ceil(z.B_combined/delta)
                    for label,bound in [('new',new),('original_union',old),('markov',markov)]:
                        e=int((g.tau_H>bound).sum());N=len(g);upper=float(beta.ppf(.95,e+1,N-e)) if e<N else 1.
                        rows.append(dict(family=fam,schedule=sched,delta=delta,certificate=label,bound=bound,exceedances=e,histories=N,frequency=e/N,upper_one_sided_95=upper,q99=g.tau_H.quantile(.99)))
            pd.DataFrame(rows).to_csv(OUT/'tail_certificates.csv',index=False)
    (OUT/'new_run_summary.json').write_text(json.dumps(summaries,indent=2))
    for kind in ['matched_a','matched_b']:
        if not (ROOT/'data'/f'{kind}.csv').exists():continue
        d=pd.read_csv(ROOT/'data'/f'{kind}.csv'); rows=[]
        for (n,k),g in d.groupby(['n','k']):
            graphmeans=g.groupby(['graph','variant']).tau_H.mean().unstack();base='base' if kind=='matched_a' else 'regular'
            for variant in graphmeans:
                if variant==base:continue
                diffs=graphmeans[variant]-graphmeans[base];lo,hi=ci(diffs);rows.append(dict(n=n,k=k,variant=variant,baseline=base,graphs=len(diffs),paired_mean_difference=diffs.mean(),ci_low=lo,ci_high=hi))
        pd.DataFrame(rows).to_csv(OUT/f'{kind}_paired_contrasts.csv',index=False)
    if (ROOT/'data'/'matched_a.csv').exists() and (ROOT/'data'/'matched_b.csv').exists():
        fig,axs=plt.subplots(1,2,figsize=(7.2,3.8),layout='constrained')
        for ax,kind in zip(axs,['matched_a','matched_b']):
            d=pd.read_csv(OUT/f'{kind}_cluster_intervals.csv')
            for (n,k),g in d.groupby(['n','k']):
                order=['base','rewired'] if kind=='matched_a' else ['regular','moderate','strong'];g=g.set_index('variant').loc[order].reset_index()
                ax.errorbar(g.variant,g.mean_tau,yerr=[g.mean_tau-g.ci_low,g.ci_high-g.mean_tau],marker='o',capsize=3,label=f'n={n}, k={k}')
            ax.set(ylabel='Mean threshold activations',title='(a) Fixed degree sequence' if kind=='matched_a' else '(b) Fixed n and m');ax.tick_params(axis='x',rotation=15);ax.legend(fontsize=9)
        fig.savefig(OUT/'Figure_3.pdf');plt.close(fig)
    # completion_analysis.py creates the final like-for-like Figure 4.

if __name__=='__main__':original();new_results();print((OUT/'original_summary.json').read_text())
