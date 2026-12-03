"""Completion tables, paired uncertainty and like-for-like probability plots."""
from pathlib import Path
import re
import math
import numpy as np
import pandas as pd
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from revision_experiments import ROOT, save_json

OUT = ROOT/'derived'
LABEL = {'uniform':'Uniform', 'degree':'Degree + 1', 'inverse':'Inverse degree', 'weight':'Weight + 1'}
COLORS = {'er':'#0072B2', 'ba':'#D55E00', 'ws':'#009E73'}
plt.rcParams.update({'font.size':11, 'axes.labelsize':11, 'legend.fontsize':10,
                     'axes.spines.top':False, 'axes.spines.right':False, 'savefig.bbox':'tight'})
rng = np.random.default_rng(20261204)


def interval(a):
    a = np.asarray(a, dtype=float)
    return np.quantile(rng.choice(a, (10000,len(a)), replace=True).mean(axis=1), [.025,.975])


def export_table(name, caption, columns, rows, note=''):
    # TeX generated from structured numerical summaries; prose edits stay in source.
    caption=re.sub(r' \(Supplementary Table S\d+\)', '', caption)
    text = '\\begin{table}[htbp]\n\\centering\\small\n\\caption{'+caption+'}\\label{tab:'+name+'}\n'
    text += '\\begin{tabular}{'+'l'*len(columns)+'}\\toprule\n'+' & '.join(columns)+' \\\\ \\midrule\n'
    text += '\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)
    text += '\n\\bottomrule\\end{tabular}\n'+('\\par\\smallskip\\parbox{.98\\linewidth}{\\footnotesize '+note+'}\n' if note else '')+'\\end{table}\n'
    (OUT/(name+'.tex')).write_text(text, encoding='utf8')


def schedulers():
    d = pd.read_csv(ROOT/'data'/'scheduler.csv')
    b = d.groupby(['family','schedule','n','graph'])[['tau_H','B_old','B_gain','B_combined']].mean().reset_index()
    rows=[]; table=[]
    for (fam,sched),g in b.groupby(['family','schedule']):
        indices=rng.integers(len(g),size=(10000,len(g)))
        means=g[['tau_H','B_old','B_gain','B_combined']].to_numpy()[indices].mean(axis=1)
        lo,hi=interval(g.tau_H); gain=g.B_old.mean()/g.B_combined.mean(); loose=g.B_combined.mean()/g.tau_H.mean()
        gi=np.quantile(means[:,1]/means[:,3],[.025,.975]); li=np.quantile(means[:,3]/means[:,0],[.025,.975])
        rows.append(dict(family=fam,schedule=sched,graphs=len(g),mean_tau=g.tau_H.mean(),tau_low=lo,tau_high=hi,mean_old=g.B_old.mean(),mean_gain=g.B_gain.mean(),mean_combined=g.B_combined.mean(),improvement=gain,improvement_low=gi[0],improvement_high=gi[1],looseness=loose,looseness_low=li[0],looseness_high=li[1]))
        table.append([fam.upper(), LABEL[sched], f'{g.tau_H.mean():.2f}', f'{g.B_old.mean():.1f}', f'{g.B_gain.mean():.1f}', f'{g.B_combined.mean():.1f}',f'{gain:.2f}',f'{loose:.2f}'])
    pd.DataFrame(rows).to_csv(OUT/'completion_scheduler_certificates.csv',index=False)
    export_table('scheduler_certificates','Scheduler-specific expectation certificates (Supplementary Table S2).',['Graph','Scheduler',r'$\overline\tau_H$',r'$\overline B_{\rm old}$',r'$\overline B_{\rm gain}$',r'$\overline B_{\rm comb}$','Gain','Loose'],table,'Gain is the ratio of mean old to mean combined certificates; Loose is mean combined divided by mean observed time. Sixteen graph units per family. Graph-bootstrap intervals for all ratios and times accompany the CSV; they are not trajectory-level guarantee intervals.')


def tails():
    d=pd.read_csv(ROOT/'data'/'tail.csv'); old=pd.read_csv(OUT/'tail_certificates.csv'); rows=[]
    for (fam,sched),g in d.groupby(['family','schedule']):
        z=g.iloc[0]
        for delta in [.1,.05,.01]:
            subset=old[(old.family==fam)&(old.schedule==sched)&np.isclose(old.delta,delta)]
            bounds={r.certificate:int(r.bound) for r in subset.itertuples()};bounds['combined_min']=min(bounds.values())
            q=float(g.tau_H.quantile(1-delta))
            for label,bound in bounds.items():
                e=int((g.tau_H>bound).sum()); N=len(g)
                rows.append(dict(family=fam,schedule=sched,delta=delta,certificate=label,bound=bound,empirical_quantile=q,exceedances=e,histories=N,upper_one_sided_95=beta.ppf(.95,e+1,N-e) if e<N else 1.))
    t=pd.DataFrame(rows);t.to_csv(OUT/'completion_tail_comparisons.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.4),layout='constrained')
    markers={'uniform':'o','degree':'s','inverse':'^','weight':'D'}
    for ax,delta,panel in zip(axs,[.05,.01],['a','b']):
        sub=t[np.isclose(t.delta,delta)&(t.certificate=='new')]
        for r in sub.itertuples():ax.scatter(r.bound,r.empirical_quantile,color=COLORS[r.family],marker=markers[r.schedule],s=50)
        lim=max(sub.bound.max(),sub.empirical_quantile.max())*1.1
        ax.plot([1,lim],[1,lim],color='.65',ls=':',lw=1)
        ax.set(xscale='log',yscale='log',xlabel=f'Theoretical {int((1-delta)*100)}% time',ylabel=f'Empirical {int((1-delta)*100)}th percentile')
        ax.set_title(f'({panel}) {int((1-delta)*100)}% conditional comparison',fontsize=11)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker='o',ls='',color=v,label=k.upper()) for k,v in COLORS.items()]+[Line2D([],[],marker=v,ls='',color='.25',label=LABEL[k]) for k,v in markers.items()]
    fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=9)
    fig.savefig(OUT/'Figure_4.pdf');plt.close(fig)
    rows=[[r.family.upper(),LABEL[r.schedule],f'{int((1-r.delta)*100)}',f'{r.empirical_quantile:.1f}',r.bound,f'{r.exceedances}/{r.histories}',f'{r.upper_one_sided_95:.5f}'] for r in t[t.certificate=='new'].itertuples()]
    export_table('tail_comparisons','Like-for-like conditional quantiles (Supplementary Table S3).',['Graph','Scheduler',r'Level (\%)','Empirical','Certified','Exceed','Upper'],rows,'Each stratum fixes graph, coloring and scheduler and contains 400 histories. Upper is the pointwise one-sided exact 95 percent binomial upper limit for exceedance probability. It is not a simultaneous confidence statement or a universal proof. Other certificates and their pointwise minimum are included in the CSV.')


def common():
    d=pd.read_csv(ROOT/'data'/'completion_common.csv');rows=[];balance=[]
    for (n,k),g in d.groupby(['n','k']):
        assert g[['m','phi0','common_H','common_X0']].nunique().max()==1
        gm=g.groupby(['graph','variant'])[['tau_H','tau_common','H','X0','clustering','assortativity','degree_variance']].mean().reset_index()
        for metric in ['tau_H','tau_common']:
            pivot=gm.pivot(index='graph',columns='variant',values=metric)
            for variant in ['moderate','strong']:
                diff=pivot[variant]-pivot.regular;lo,hi=interval(diff)
                rows.append(dict(n=n,k=k,target=metric,variant=variant,regular_mean=pivot.regular.mean(),variant_mean=pivot[variant].mean(),paired_difference=diff.mean(),low=lo,high=hi,graphs=len(diff),common_H=int(g.common_H.iloc[0]),common_X0=int(g.common_X0.iloc[0])))
        for metric in ['clustering','assortativity']:
            reg=gm[gm.variant=='regular'][metric].dropna()
            for variant in ['regular','moderate','strong']:
                a=gm[gm.variant==variant][metric].dropna();sd=math.sqrt((a.var()+reg.var())/2) if len(a)>1 and len(reg)>1 else np.nan
                balance.append(dict(n=n,k=k,metric=metric,variant=variant,mean=a.mean(),minimum=a.min(),maximum=a.max(),standardized_difference=(a.mean()-reg.mean())/sd if sd>0 else np.nan,overlap_regular=bool(len(a) and len(reg) and max(a.min(),reg.min())<=min(a.max(),reg.max()))))
    out=pd.DataFrame(rows);out.to_csv(OUT/'completion_common_contrasts.csv',index=False);pd.DataFrame(balance).to_csv(OUT/'completion_covariate_balance.csv',index=False)
    d.groupby(['n','k','variant'])[['tau_H','tau_common','tau_NE','H','X0','common_H','common_X0','clustering','assortativity']].mean().to_csv(OUT/'completion_common_means.csv')
    table=[[r.n,r.k,r.variant, 'Own' if r.target=='tau_H' else 'Common', f'{r.regular_mean:.2f}',f'{r.variant_mean:.2f}',f'{r.paired_difference:.2f}',f'[{r.low:.2f}, {r.high:.2f}]'] for r in out.itertuples()]
    export_table('common_threshold','Shared-start, common-ceiling sensitivity (Supplementary Table S4).',['n','k','Variance','Target','Regular','Other','Difference','95\% CI'],table,'All starts are monochromatic. Energy and excess above the common ceiling are identical across degree sequences at each n,k. Variance labels moderate/strong denote degree variances 16/36 versus 0. Intervals resample eight paired graph blocks. Clustering is not balanced, so these are not causal degree-variance estimates.')


def survival():
    d=pd.read_csv(ROOT/'data'/'completion_survival.csv');ex=pd.read_csv(OUT/'completion_exact_survival.csv');rows=[];curves=[]
    fig,axs=plt.subplots(3,2,figsize=(7.2,8),layout='constrained')
    for ax,((graph,schedule),exact) in zip(axs.flat,ex.groupby(['graph','schedule'])):
        ax.plot(exact.t,exact.survival,color='black',lw=1.7,label='Exact')
        for mode,color in [('naive','#0072B2'),('event','#D55E00')]:
            vals=d[(d.graph==graph)&(d.schedule==schedule)&(d['mode']==mode)].tau_H.to_numpy();N=len(vals);assert N==1000
            counts=np.array([(vals>t).sum() for t in exact.t]);emp=counts/N
            lo=np.array([beta.ppf(.025,v,N-v+1) if v else 0 for v in counts]);hi=np.array([beta.ppf(.975,v+1,N-v) if v<N else 1 for v in counts])
            discrepancy=float(np.max(np.abs(emp-exact.survival.to_numpy())));dkw=math.sqrt(math.log(2/.01)/(2*N))
            rows.append(dict(graph=graph,schedule=schedule,mode=mode,N=N,max_discrepancy=discrepancy,dkw_99=dkw,inside_dkw=discrepancy<=dkw))
            curves += [dict(graph=graph,schedule=schedule,mode=mode,t=int(t),exact=float(e),empirical=float(a),ci_low=float(l),ci_high=float(h)) for t,e,a,l,h in zip(exact.t,exact.survival,emp,lo,hi)]
            ax.step(exact.t,emp,where='post',color=color,label='Attempted' if mode=='naive' else 'Event',lw=1)
            ax.fill_between(exact.t,lo,hi,step='post',color=color,alpha=.14)
        ax.set(xlim=(0,30),ylim=(-.02,1.02),xlabel='Attempted activations',ylabel='Survival probability',title=f'{graph.replace("_"," ")} / {schedule}')
    axs[0,0].legend();fig.savefig(OUT/'Completion_Survival.pdf');plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'completion_survival_discrepancies.csv',index=False);pd.DataFrame(curves).to_csv(OUT/'completion_survival_curves.csv',index=False)
    export_table('survival_checks','Exact versus Monte Carlo survival (Supplementary Table S5).',['Graph','Scheduler','Simulator','N','Max gap','99\% DKW'],[[r['graph'].replace('_',' '),r['schedule'],r['mode'],r['N'],f"{r['max_discrepancy']:.4f}",f"{r['dkw_99']:.4f}"] for r in rows],'Maximum discrepancies use every integer time 0--100, fixed before simulation. DKW coverage is uniform in time within one stratum/simulator, not simultaneous over strata. Curves display 0--30 and pointwise exact 95 percent binomial intervals; all evaluated times are supplied.')


def runtime():
    p=ROOT/'data'/'completion_runtime.csv'
    if not p.exists():return
    d=pd.read_csv(p)
    if len(d)!=2304:return
    graph=d.groupby(['family','budget','mode','n','graph'])[['cut_fraction','cut','elapsed','setup_seconds','overshoot_seconds','graph_generation_seconds','end_to_end_seconds','starts','equilibria']].mean().reset_index()
    rows=[]
    for (fam,budget,mode),g in graph.groupby(['family','budget','mode']):
        lo,hi=interval(g.cut_fraction)
        rows.append(dict(family=fam,budget=budget,mode=mode,graphs=len(g),mean_cut_fraction=g.cut_fraction.mean(),low=lo,high=hi,mean_cut=g.cut.mean(),mean_elapsed=g.elapsed.mean(),mean_setup=g.setup_seconds.mean(),mean_generation=g.graph_generation_seconds.mean(),mean_end_to_end=g.end_to_end_seconds.mean(),mean_starts=g.starts.mean(),mean_equilibria=g.equilibria.mean(),max_overshoot=d[(d.family==fam)&(d.budget==budget)&(d['mode']==mode)].overshoot_seconds.max()))
    out=pd.DataFrame(rows);out.to_csv(OUT/'completion_runtime_summary.csv',index=False)
    contrasts=[]
    for (fam,budget),g in graph.groupby(['family','budget']):
        pivot=g.pivot(index=['n','graph'],columns='mode',values='cut_fraction')
        for mode in ['improving','event','multistart']:
            diff=pivot[mode]-pivot.naive;lo,hi=interval(diff);contrasts.append(dict(family=fam,budget=budget,mode=mode,graphs=len(diff),paired_gain=diff.mean(),low=lo,high=hi))
    pd.DataFrame(contrasts).to_csv(OUT/'completion_runtime_contrasts.csv',index=False)
    export_table('runtime_budget','Matched optimization-time allowances (Supplementary Table S6).',['Graph','ms','Mode','Cut / m','95\% CI','Actual ms','Starts'],[[r.family.upper(),int(r.budget*1000),r.mode,f'{r.mean_cut_fraction:.4f}',f'[{r.low:.4f}, {r.high:.4f}]',f'{1000*r.mean_elapsed:.2f}',f'{r.mean_starts:.2f}'] for r in out.itertuples()],'Eight graph units per family, two shared initial states and three timing repeats. Initialization, active-set maintenance and restarts are timed. Single-start methods may finish early. Generation is timed separately; end-to-end times and overshoots are in CSV. Budgets are allowances, not identical realized elapsed times. Outcomes under deadlines depend on hardware and are not bitwise replay promises.')


if __name__=='__main__':
    schedulers();tails();common();survival();runtime()
    print(pd.read_csv(OUT/'completion_common_contrasts.csv').to_string(index=False))
    print(pd.read_csv(OUT/'completion_survival_discrepancies.csv').to_string(index=False))
