"""Private revision experiment engine; reproducible, bounded, resumable CPU runs."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, hashlib, itertools, json, math, platform, sys, time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import psutil
from scipy.stats import beta

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'original'/'src'))
from competitive_recoloring.graphs import make_graph
MASTER=20261203
URL='https://github.com/Ranjan-V/Competitive-Graph-Recoloring/tree/v1.1-scientific-reports-upgrade'

def seed(*items):
    return int.from_bytes(hashlib.sha256(repr((MASTER,items)).encode()).digest()[:4],'little')

def save_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8'); tmp.replace(path)

def harmonic(r):
    return math.fsum(1/j for j in range(1,int(r)+1))

def probabilities(deg,k,schedule):
    w=deg-deg//k
    a={'uniform':np.ones(len(deg)), 'degree':deg+1., 'inverse':1./(deg+1.), 'weight':w+1.}[schedule]
    return a/a.sum()

def params(G,c,k,p):
    deg=np.array([G.degree(i) for i in range(len(G))]); b=deg//k; w=deg-b
    phi=sum(c[u]==c[v] for u,v in G.edges()); S=int(b.sum()); H=S//2; eps=S%2; X=max(phi-H,0)
    pos=deg>0; star=float(p[pos].min()) if pos.any() else 1.
    lam=float((p[pos]/w[pos]).min()) if pos.any() else 1.
    old=math.fsum(1/(2*r-eps) for r in range(1,X+1))/lam
    gain=harmonic(X)/star; combined=min(old,gain)
    return dict(n=len(G),m=G.number_of_edges(),k=k,phi0=int(phi),H=H,X0=X,epsilon=eps,W=int(w.max(initial=0)),Delta=int(deg.max(initial=0)),p_star=star,lambda_=lam,B_old=old,B_gain=gain,B_combined=combined,B_trivial=X/star,
                density=nx.density(G),degree_variance=float(deg.var()),clustering=nx.average_clustering(G),components=nx.number_connected_components(G))

def simulate(G,k,initial,p,rng,mode='event',verify=False,limit=60.):
    start=time.perf_counter(); n=len(G); adj=[tuple(G[i]) for i in range(n)]; c=np.array(initial,dtype=int).copy()
    result=params(G,c,k,p); H=result['H']; phi=result['phi0']; counts=np.zeros((n,k),dtype=int)
    for i in range(n):
        for j in adj[i]: counts[i,c[j]]+=1
    best=counts.argmin(axis=1); gains=counts[np.arange(n),c]-counts[np.arange(n),best]
    active=gains>0; attempts=0; moves=0; threshold=0 if phi<=H else None; threshold_phi=phi if phi<=H else None; evaluations=n
    while active.any():
        if time.perf_counter()-start>limit:
            return {**result,'tau_H':threshold,'tau_NE':None,'censored':True,'accepted':moves,'attempts':attempts,'final_phi':int(phi),'elapsed':time.perf_counter()-start,'evaluations':evaluations,'cut_H':None}
        if mode=='naive':
            i=int(rng.choice(n,p=p)); attempts+=1
            if not active[i]: continue
        else:
            ids=np.flatnonzero(active); weights=p[ids]; mass=float(weights.sum())
            attempts+=int(rng.geometric(min(mass,1.))) if mode=='event' else 1
            i=int(rng.choice(ids,p=weights/mass))
        old=int(c[i]); new=int(best[i]); phi-=int(gains[i]); c[i]=new; moves+=1
        for j in adj[i]: counts[j,old]-=1; counts[j,new]+=1
        affected=np.array((i,*adj[i]),dtype=int); best[affected]=counts[affected].argmin(axis=1)
        gains[affected]=counts[affected,c[affected]]-counts[affected,best[affected]]; active[affected]=gains[affected]>0; evaluations+=len(affected)
        if threshold is None and phi<=H: threshold=attempts; threshold_phi=phi
        if verify:
            assert phi==sum(c[u]==c[v] for u,v in G.edges())
            for j in range(n): assert counts[j].tolist()==[sum(c[v]==a for v in adj[j]) for a in range(k)]
    assert threshold is not None
    return {**result,'tau_H':threshold,'tau_NE':attempts,'censored':False,'accepted':moves,'attempts':attempts,'final_phi':int(phi),'elapsed':time.perf_counter()-start,'evaluations':evaluations,'cut_H':G.number_of_edges()-threshold_phi}

def task_specs(kind):
    if kind=='scheduler':
        for fam,n,k,g,rep,sched in itertools.product(['er','ba','ws'],[100,200],[2,4],range(8),range(12),['uniform','degree','inverse','weight']):
            yield dict(kind=kind,family=fam,n=n,k=k,graph=g,rep=rep,schedule=sched)
    if kind=='tail':
        for fam,sched,rep in itertools.product(['er','ba','ws'],['uniform','degree','inverse','weight'],range(400)):
            yield dict(kind=kind,family=fam,n=100,k=4,graph=0,rep=rep,schedule=sched)
    if kind=='matched_a':
        for n,k,g,rep,variant in itertools.product([100,200],[2,4],range(8),range(12),['base','rewired']):
            yield dict(kind=kind,family='ba',n=n,k=k,graph=g,rep=rep,schedule='uniform',variant=variant)
    if kind=='matched_b':
        for n,k,g,rep,variant in itertools.product([100,200],[2,4],range(8),range(12),['regular','moderate','strong']):
            yield dict(kind=kind,family='degree_sequence',n=n,k=k,graph=g,rep=rep,schedule='uniform',variant=variant)
    if kind=='algorithm':
        for fam,n,k,g,rep,mode in itertools.product(['er','ba','ws'],[100,200],[2,4],range(8),range(3),['random','naive','improving','event','multistart']):
            yield dict(kind=kind,family=fam,n=n,k=k,graph=g,rep=rep,schedule='uniform',mode=mode)

@lru_cache(maxsize=30)
def graph_for(kind,fam,n,g,variant=''):
    s=seed(kind,fam,n,g)
    if kind=='matched_b':
        deg={'regular':[8]*n,'moderate':[4]*(n//2)+[12]*(n//2),'strong':[2]*(n//2)+[14]*(n//2)}[variant]
        assert nx.is_graphical(deg); G=nx.havel_hakimi_graph(deg)
    else: G=make_graph(fam,n=n,average_degree=8,seed=s)
    successful=0
    if variant in ('rewired','regular','moderate','strong'):
        before=dict(G.degree()); target=10*G.number_of_edges()
        try: nx.double_edge_swap(G,nswap=target,max_tries=100*G.number_of_edges(),seed=seed(s,variant)); successful=target
        except nx.NetworkXAlgorithmError: raise RuntimeError('Finite swap budget exhausted; no silent partial count')
        assert dict(G.degree())==before
    return G,successful

def run_task(t):
    ident=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()[:20]; path=ROOT/'data'/'checkpoints'/t['kind']/(ident+'.json')
    if path.exists(): return json.loads(path.read_text())
    G,swaps=graph_for(t['kind'],t['family'],t['n'],t['graph'],t.get('variant',''))
    k=t['k']; deg=np.array([G.degree(i) for i in range(len(G))]); p=probabilities(deg,k,t['schedule'])
    initial_rng=np.random.default_rng(seed(t['kind'],t['family'],t['n'],k,t['graph'],t['rep'],'init'))
    c=np.zeros(len(G),dtype=int) if t['kind']=='tail' else initial_rng.integers(k,size=len(G))
    rng=np.random.default_rng(seed('history',t)); mode=t.get('mode','event')
    if mode=='random':
        out=params(G,c,k,p); out.update(tau_H=None,tau_NE=None,censored=False,accepted=0,attempts=0,final_phi=out['phi0'],elapsed=0.,evaluations=0,cut_H=None)
    elif mode=='multistart':
        candidates=[simulate(G,k,c if j==0 else rng.integers(k,size=len(G)),p,rng) for j in range(4)]
        out=min(candidates,key=lambda v:v['final_phi']).copy()
        for key in ('elapsed','evaluations','accepted','attempts'): out[key]=sum(v[key] for v in candidates)
        out['tau_H']=None; out['tau_NE']=None
    else: out=simulate(G,k,c,p,rng,mode=mode)
    assort=nx.degree_assortativity_coefficient(G) if len(set(deg))>1 else 0.
    out.update(t); out.update(id=ident,successful_swaps=swaps,assortativity=float(assort) if math.isfinite(assort) else None,cut=G.number_of_edges()-out['final_phi'],process_rss=psutil.Process().memory_info().rss)
    save_json(path,out); return out

def run_grid(kind,pilot=False):
    tasks=list(task_specs(kind)); tasks=tasks[:12] if pilot else tasks
    start=time.perf_counter(); peak=0; proc=psutil.Process()
    outpath=ROOT/'data'/f'{kind}{"_pilot" if pilot else ""}.csv'
    with ProcessPoolExecutor(max_workers=2) as pool, outpath.open('w',newline='',encoding='utf8') as f:
        writer=None
        for index,row in enumerate(pool.map(run_task,tasks,chunksize=8)):
            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush()
            mem=proc.memory_info().rss+sum(c.memory_info().rss for c in proc.children(recursive=True) if c.is_running()); peak=max(peak,mem)
            if mem>2_000_000_000: raise MemoryError('Revision process RSS exceeds conservative 2GB cap')
            if index%300==0: print(kind,index,len(tasks),flush=True)
    stats=dict(kind=kind,pilot=pilot,runs=len(tasks),seconds=time.perf_counter()-start,aggregate_rss_sampled_max_bytes=peak,workers=2,threads_per_worker=1)
    save_json(ROOT/'derived'/f'{kind}{"_pilot" if pilot else ""}_hardware.json',stats);print(stats,flush=True)

def exact(pilot=False):
    start=time.perf_counter(); rows=[]; graphs=[g for g in nx.graph_atlas_g() if 2<=len(g)<=5 and nx.is_connected(g)]
    graphs+= [nx.empty_graph(3),nx.disjoint_union(nx.path_graph(2),nx.empty_graph(2)),nx.disjoint_union(nx.path_graph(2),nx.path_graph(2))]
    if pilot:graphs=graphs[:2]
    for gi,G in enumerate(graphs):
        n=len(G); edges=list(G.edges()); deg=[G.degree(i) for i in range(n)]
        for k in [2,3]:
            states=list(itertools.product(range(k),repeat=n)); energies={c:sum(c[u]==c[v] for u,v in edges) for c in states}; H=sum(d//k for d in deg)//2; eps=sum(d//k for d in deg)%2; W=max(d-d//k for d in deg)
            transitions={}
            for c in states:
                tr=[]
                for i in range(n):
                    counts=[sum(c[j]==a for j in G[i]) for a in range(k)]; best=min(counts); gain=counts[c[i]]-best
                    if gain:
                        new=list(c);new[i]=counts.index(best);tr.append((i,tuple(new),gain))
                transitions[c]=tr; X=max(energies[c]-H,0)
                assert sum(t[2] for t in tr)>=2*energies[c]-sum(d//k for d in deg)
                assert sum(deg[i]-deg[i]//k for i,_,_ in tr)>=2*energies[c]-sum(d//k for d in deg)
                if X:assert sum(min(t[2],X) for t in tr)>=X
                if not tr: assert energies[c]<=H
            for sched in ['uniform','degree','inverse','weight']:
                raw={'uniform':[F(1)]*n,'degree':[F(d+1) for d in deg],'inverse':[F(1,d+1) for d in deg],'weight':[F(d-d//k+1) for d in deg]}[sched]; p=[v/sum(raw) for v in raw]; star=min((p[i] for i in range(n) if deg[i]),default=F(1)); lam=min((p[i]/(deg[i]-deg[i]//k) for i in range(n) if deg[i]),default=F(1)); E={}; EN={}
                for c in sorted(states,key=energies.get):
                    tr=transitions[c]; mass=sum((p[i] for i,_,_ in tr),F(0)); X=max(energies[c]-H,0)
                    E[c]=(1+sum((p[i]*E[new] for i,new,_ in tr),F(0)))/mass if X else F(0)
                    EN[c]=(1+sum((p[i]*EN[new] for i,new,_ in tr),F(0)))/mass if tr else F(0)
                    old=sum((F(1,2*r-eps) for r in range(1,X+1)),F(0))/lam; gain=sum((F(1,r) for r in range(1,X+1)),F(0))/star
                    assert E[c]<=min(old,gain,F(X)/star)
                    if k>max(deg):
                        high=F(n,2)*sum((F(1,r) for r in range(1,energies[c]+1)),F(0))
                        if sched=='uniform':assert EN[c]<=high
                        if max(deg)<=1 and sched=='uniform':assert EN[c]==high
                    rows.append(dict(graph=gi,n=n,m=len(edges),k=k,schedule=sched,state=''.join(map(str,c)),phi=energies[c],X=X,exact_E=float(E[c]),B_old=float(old),B_gain=float(gain),B_combined=float(min(old,gain)),OPT_cut=len(edges)-min(energies.values()),cut=len(edges)-energies[c],equilibrium=not bool(tr),threshold=energies[c]<=H,guarantee=len(edges)-H))
                if n<=4:
                    survival={c:float(energies[c]>H) for c in states}
                    for t in range(1,101):
                        survival={c:((1-float(sum((p[i] for i,_,_ in transitions[c]),F(0))))*survival[c]+sum(float(p[i])*survival[new] for i,new,_ in transitions[c])) if energies[c]>H else 0. for c in states}
                        for c in states:
                            bound=min(1,max(energies[c]-H,0)*(1-float(star))**t)
                            assert survival[c]<=bound+1e-12
        print('exact graph',gi,'/',len(graphs),flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'data'/f'exact{"_pilot" if pilot else ""}.csv',index=False)
    save_json(ROOT/'derived'/f'exact{"_pilot" if pilot else ""}_audit.json',dict(config_scheduler_cases=len(rows),graphs=len(graphs),seconds=time.perf_counter()-start,rational_expectations=True,failures=0,survival_horizon=100,max_n=5))

def verify_simulators():
    rows=[]
    for gi,G in enumerate([nx.empty_graph(3),nx.path_graph(2),nx.path_graph(4),nx.cycle_graph(4),nx.disjoint_union(nx.path_graph(2),nx.path_graph(2))]):
        for k,sched in itertools.product([2,3],['uniform','degree','inverse','weight']):
            p=probabilities(np.array([G.degree(i) for i in range(len(G))]),k,sched); initial=np.zeros(len(G),dtype=int)
            for mode in ['naive','event','improving']:
                for rep in range(200):
                    r=simulate(G,k,initial,p,np.random.default_rng(seed('verify',gi,k,sched,mode,rep)),mode,verify=True);rows.append(dict(graph=gi,k=k,schedule=sched,mode=mode,tau_H=r['tau_H'],tau_NE=r['tau_NE']))
    pd.DataFrame(rows).to_csv(ROOT/'data'/'simulator_checks.csv',index=False)
    print('simulator checks',len(rows),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('kind');ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    if a.kind=='exact':exact(a.pilot)
    elif a.kind=='verify':verify_simulators()
    else:run_grid(a.kind,a.pilot)
