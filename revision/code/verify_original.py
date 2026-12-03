"""Verify representative submitted trajectories without overwriting frozen data."""
import sys,time,json
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'original'/'src'))
from competitive_recoloring.graphs import make_graph
from competitive_recoloring.simulation import run_uniform_activation_recoloring
d=pd.read_csv(ROOT/'original'/'relaxation_replay.csv'); rows=[]
for _,r in d.groupby(['family','n']).head(1).iterrows():
    start=time.perf_counter();G=make_graph(r.family,n=int(r.n),average_degree=float(r.average_degree),seed=int(r.seed));a,_=run_uniform_activation_recoloring(G,int(r.k_colors),seed=int(r.seed)+1,verify=True)
    keys={'m':a.m,'recolor_steps':a.recolor_steps,'activation_count':a.activation_count,'initial_potential':a.initial_potential,'final_potential':a.final_potential,'threshold_activation_count':a.threshold_activation_count}
    assert all(int(r[k])==int(v) for k,v in keys.items()),(r.to_dict(),keys)
    rows.append(dict(family=r.family,n=int(r.n),seconds=time.perf_counter()-start,match=True))
pd.DataFrame(rows).to_csv(ROOT/'derived'/'original_replay_pilot.csv',index=False)
print(rows)
