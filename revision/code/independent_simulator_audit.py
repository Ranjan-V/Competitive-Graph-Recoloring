"""Independent full-neighborhood reference and distribution-level checks."""
import itertools,json,time
import networkx as nx,numpy as np,pandas as pd
from revision_experiments import ROOT,seed,simulate,probabilities

def reference(G,k,c,p,history_seed):
    rng=np.random.default_rng(history_seed);c=list(c);phi=sum(c[u]==c[v] for u,v in G.edges());H=sum(d//k for _,d in G.degree())//2;threshold=0 if phi<=H else None;clock=0;moves=0
    while True:
        counts=[[sum(c[j]==a for j in G[i]) for a in range(k)] for i in range(len(G))]
        gains=[counts[i][c[i]]-min(counts[i]) for i in range(len(G))]
        if not any(gains):break
        i=int(rng.choice(len(G),p=p));clock+=1
        if gains[i]>0:
            c[i]=counts[i].index(min(counts[i]));moves+=1;phi=sum(c[u]==c[v] for u,v in G.edges())
            if threshold is None and phi<=H:threshold=clock
    return threshold,clock,moves,phi

rows=[]
for gi,G in enumerate([nx.empty_graph(4),nx.path_graph(2),nx.path_graph(5),nx.complete_graph(5),nx.star_graph(5),nx.cycle_graph(5)]):
    for k,sch,rep in itertools.product([2,3],['uniform','degree','inverse','weight'],range(10)):
        c=np.random.default_rng(seed('reference',gi,k,rep)).integers(k,size=len(G));p=probabilities(np.array([G.degree(i) for i in range(len(G))]),k,sch);s=seed('clock',gi,k,sch,rep)
        a=simulate(G,k,c,p,np.random.default_rng(s),mode='naive',verify=True);b=reference(G,k,c,p,s)
        assert (a['tau_H'],a['tau_NE'],a['accepted'],a['final_phi'])==b
        rows.append(dict(graph=gi,k=k,schedule=sch,rep=rep,match=True))
pd.DataFrame(rows).to_csv(ROOT/'derived'/'independent_reference_checks.csv',index=False)
checks=pd.read_csv(ROOT/'data'/'simulator_checks.csv');exact=pd.read_csv(ROOT/'data'/'exact.csv');atlas=[g for g in nx.graph_atlas_g() if 2<=len(g)<=5 and nx.is_connected(g)];atlas += [nx.empty_graph(3),nx.disjoint_union(nx.path_graph(2),nx.empty_graph(2)),nx.disjoint_union(nx.path_graph(2),nx.path_graph(2))];graphs=[nx.empty_graph(3),nx.path_graph(2),nx.path_graph(4),nx.cycle_graph(4),nx.disjoint_union(nx.path_graph(2),nx.path_graph(2))]
dist=[]
for (gi,k,sch,mode),group in checks.groupby(['graph','k','schedule','mode']):
    if mode=='improving':continue
    G=graphs[gi];idx=next(i for i,g in enumerate(atlas) if nx.is_isomorphic(g,G)); ex=exact[(exact.graph==idx)&(exact.k==k)&(exact.schedule==sch)&(exact.phi==G.number_of_edges())].exact_E.iloc[0]
    mean=group.tau_H.mean();se=group.tau_H.std()/np.sqrt(len(group));dist.append(dict(graph=gi,k=k,schedule=sch,mode=mode,exact=ex,mean=mean,se=se,within_6se=abs(mean-ex)<=6*se+1e-10))
pd.DataFrame(dist).to_csv(ROOT/'derived'/'simulator_exact_comparison.csv',index=False)
assert all(r['within_6se'] for r in dist)
print('independent deterministic reference',len(rows),'distribution comparisons',len(dist))
