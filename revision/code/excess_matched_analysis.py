"""Prespecified same-excess sensitivity using only initial-state covariates."""
import numpy as np,pandas as pd
from revision_experiments import ROOT
d=pd.read_csv(ROOT/'data'/'matched_a.csv'); rows=[];rng=np.random.default_rng(20261203)
for (n,k,g),v in d.groupby(['n','k','graph']):
    cells=v.groupby(['variant','X0']).tau_H.agg(['mean','count']); diffs=[]; weights=[]
    levels=sorted(set(v[v.variant=='base'].X0)&set(v[v.variant=='rewired'].X0))
    for x in levels:
        a=cells.loc[('base',x)];b=cells.loc[('rewired',x)];weight=min(a['count'],b['count']);diffs.append(b['mean']-a['mean']);weights.append(weight)
    if weights:rows.append(dict(n=n,k=k,graph=g,shared_levels=len(levels),matched_mass=sum(weights),mean_difference=np.average(diffs,weights=weights)))
r=pd.DataFrame(rows);r.to_csv(ROOT/'derived'/'matched_a_same_excess_graphs.csv',index=False);s=[]
for (n,k),g in r.groupby(['n','k']):
    vals=g.mean_difference.to_numpy();boot=rng.choice(vals,size=(10000,len(vals)),replace=True).mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);s.append(dict(n=n,k=k,graphs=len(vals),mean_difference=vals.mean(),ci_low=lo,ci_high=hi))
pd.DataFrame(s).to_csv(ROOT/'derived'/'matched_a_same_excess_summary.csv',index=False)
print(pd.DataFrame(s).to_string(index=False))
