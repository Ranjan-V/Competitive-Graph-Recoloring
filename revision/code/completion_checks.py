"""Read-only completion-data integrity and independent engine comparisons."""
import itertools
import numpy as np
import pandas as pd
from revision_experiments import ROOT, graph_for, simulate
from completion_experiments import dual_threshold, seed

checks=0
for n,k,variant,rep in itertools.product([100,200],[2,4],['regular','moderate','strong'],range(2)):
    G,_=graph_for('matched_b','degree_sequence',n,0,variant);p=np.full(n,1/n)
    s=seed('common',n,k,0,rep)
    a=dual_threshold(G,k,p,np.random.default_rng(s),sum(d//k for _,d in graph_for('matched_b','degree_sequence',n,0,'regular')[0].degree())//2)
    b=simulate(G,k,np.zeros(n,dtype=int),p,np.random.default_rng(s),verify=True)
    assert (a['tau_H'],a['tau_NE'],a['accepted'])==(b['tau_H'],b['tau_NE'],b['accepted'])
    checks+=1
d=pd.read_csv(ROOT/'data'/'completion_common.csv');assert len(d)==1152 and d.id.nunique()==len(d)
assert (d.tau_common<=d.tau_H).all() and (d.tau_H<=d.tau_NE).all()
assert d.groupby(['n','k'])[['m','phi0','common_H','common_X0']].nunique().max().max()==1
s=pd.read_csv(ROOT/'data'/'completion_survival.csv');assert len(s)==12000 and not s.censored.any()
assert s.groupby(['graph','schedule','mode']).size().eq(1000).all()
r=pd.read_csv(ROOT/'data'/'completion_runtime.csv');assert len(r)==2304 and r.timing_version.eq(2).all()
assert r.groupby(['family','n','k','graph','initial']).initial_phi.nunique().eq(1).all()
finished=r[(r['mode']!='multistart')&(r.equilibria==1)]
assert finished.groupby(['family','n','k','graph','initial','mode'])[['cut','accepted','clock_units']].nunique().max().max()==1
surv=pd.read_csv(ROOT/'derived'/'completion_survival_discrepancies.csv');assert surv.inside_dkw.all()
print('PASS',checks,'dual-threshold/reference comparisons; all completion rows unique, ordered, balanced; shared histories and initial states checked; exact-survival discrepancies within prespecified bands.')
