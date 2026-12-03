"""Prespecified completion checks; does not alter earlier observations."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, hashlib, itertools, json, math, threading, time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
import networkx as nx
import numpy as np
import pandas as pd
import psutil
from revision_experiments import ROOT, graph_for, probabilities, params, save_json, simulate


def seed(*items):
    return int.from_bytes(hashlib.sha256(repr((20261204, items)).encode()).digest()[:4], 'little')


def dual_threshold(G, k, p, rng, ceiling):
    n = len(G); c = np.zeros(n, dtype=int)
    out = params(G, c, k, p); phi = out['phi0']; H = out['H']
    adj = [tuple(G[i]) for i in range(n)]
    counts = np.zeros((n, k), dtype=int)
    counts[:, 0] = [G.degree(i) for i in range(n)]
    best = counts.argmin(axis=1)
    gains = counts[np.arange(n), c] - counts[np.arange(n), best]
    clock = moves = 0; th = 0 if phi <= H else None; tc = 0 if phi <= ceiling else None
    while (gains > 0).any():
        ids = np.flatnonzero(gains > 0); mass = p[ids].sum()
        clock += int(rng.geometric(min(1., mass)))
        i = int(rng.choice(ids, p=p[ids] / mass)); old = c[i]; new = best[i]
        phi -= int(gains[i]); c[i] = new; moves += 1
        for j in adj[i]: counts[j, old] -= 1; counts[j, new] += 1
        affected = np.array((i, *adj[i]), dtype=int)
        best[affected] = counts[affected].argmin(axis=1)
        gains[affected] = counts[affected, c[affected]] - counts[affected, best[affected]]
        if th is None and phi <= H: th = clock
        if tc is None and phi <= ceiling: tc = clock
    assert phi == sum(c[u] == c[v] for u, v in G.edges())
    assert tc is not None and th is not None and tc <= th <= clock
    return out | dict(tau_H=th, tau_common=tc, common_H=ceiling,
                      common_X0=out['phi0']-ceiling, tau_NE=clock, accepted=moves)


@lru_cache(maxsize=6)
def small_graph(name):
    return {'path4': nx.path_graph(4), 'cycle4': nx.cycle_graph(4),
            'matching_isolates': nx.disjoint_union(nx.disjoint_union(nx.path_graph(2), nx.path_graph(2)), nx.empty_graph(2))}[name]


def task_specs(kind):
    if kind == 'common':
        for n, k, g, rep, variant in itertools.product([100, 200], [2, 4], range(8), range(12), ['regular', 'moderate', 'strong']):
            yield dict(kind=kind, n=n, k=k, graph=g, rep=rep, variant=variant)
    elif kind == 'survival':
        for graph, schedule, mode, rep in itertools.product(['path4', 'cycle4', 'matching_isolates'], ['uniform', 'inverse'], ['naive', 'event'], range(1000)):
            yield dict(kind=kind, graph=graph, schedule=schedule, mode=mode, rep=rep)
    elif kind == 'runtime':
        for family, n, k, graph, initial, budget, timing_rep, mode in itertools.product(['er', 'ba', 'ws'], [100, 200], [2, 4], range(4), range(2), [.01, .05], range(3), ['naive', 'improving', 'event', 'multistart']):
            yield dict(kind=kind, family=family, n=n, k=k, graph=graph, initial=initial,
                       budget=budget, timing_rep=timing_rep, mode=mode, timing_version=2)


def timed_search(G, k, initial_seed, history_seed, mode, budget):
    start = time.perf_counter(); deadline = start + budget
    rng = np.random.default_rng(history_seed)
    init_rng = np.random.default_rng(initial_seed)
    n = len(G); m = G.number_of_edges(); adj = [tuple(G[i]) for i in range(n)]
    best_phi = m; moves = attempts = starts = equilibria = 0; setup_seconds = 0.
    first_phi = None; incomplete_initialization = False
    while time.perf_counter() < deadline:
        setup_start = time.perf_counter()
        c = init_rng.integers(k, size=n) if starts == 0 else rng.integers(k, size=n)
        phi = sum(c[u] == c[v] for u, v in G.edges())
        if first_phi is None: first_phi = int(phi)
        best_phi = min(best_phi, phi)
        counts = np.zeros((n, k), dtype=int)
        starts += 1
        for i in range(n):
            if time.perf_counter() >= deadline:
                incomplete_initialization = True; break
            for j in adj[i]: counts[i, c[j]] += 1
        if incomplete_initialization:
            setup_seconds += time.perf_counter()-setup_start; break
        best = counts.argmin(axis=1); gains = counts[np.arange(n), c] - counts[np.arange(n), best]
        setup_seconds += time.perf_counter()-setup_start
        while time.perf_counter() < deadline and (gains > 0).any():
            if mode == 'naive':
                i = int(rng.integers(n)); attempts += 1
                if gains[i] <= 0: continue
            else:
                ids = np.flatnonzero(gains > 0)
                i = int(ids[rng.integers(len(ids))])
                attempts += int(rng.geometric(len(ids)/n)) if mode in ('event', 'multistart') else 1
            old = c[i]; new = best[i]; phi -= int(gains[i]); c[i] = new; moves += 1
            best_phi = min(best_phi, phi)
            for j in adj[i]: counts[j, old] -= 1; counts[j, new] += 1
            affected = np.array((i, *adj[i]), dtype=int)
            best[affected] = counts[affected].argmin(axis=1)
            gains[affected] = counts[affected, c[affected]]-counts[affected, best[affected]]
        if not (gains > 0).any(): equilibria += 1
        if mode != 'multistart': break
    elapsed = time.perf_counter()-start
    return dict(cut=int(m-best_phi), cut_fraction=float((m-best_phi)/m), m=m,
                initial_phi=first_phi, elapsed=elapsed, setup_seconds=setup_seconds,
                overshoot_seconds=max(0., elapsed-budget), starts=starts,
                equilibria=equilibria, accepted=moves, clock_units=attempts,
                incomplete_initialization=incomplete_initialization)


@lru_cache(maxsize=48)
def runtime_graph(family, n, graph):
    start = time.perf_counter()
    # Reconstruct the already selected algorithm graph; include its actual generation cost.
    G, _ = graph_for('algorithm', family, n, graph)
    return G, time.perf_counter()-start


def run_task(t):
    ident = hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()[:20]
    path = ROOT/'data'/'completion_checkpoints'/t['kind']/(ident+'.json')
    if path.exists(): return json.loads(path.read_text())
    if t['kind'] == 'common':
        G, _ = graph_for('matched_b', 'degree_sequence', t['n'], t['graph'], t['variant'])
        k = t['k']; n = len(G); p = np.full(n, 1/n)
        ceilings = [sum(d//k for _, d in graph_for('matched_b', 'degree_sequence', n, t['graph'], v)[0].degree())//2 for v in ['regular', 'moderate', 'strong']]
        out = dual_threshold(G, k, p, np.random.default_rng(seed('common', n, k, t['graph'], t['rep'])), max(ceilings))
        deg = np.array([G.degree(i) for i in G]); out['assortativity'] = float(nx.degree_assortativity_coefficient(G)) if deg.var() else None
    elif t['kind'] == 'survival':
        G = small_graph(t['graph']); n = len(G)
        p = probabilities(np.array([G.degree(i) for i in G]), 2, t['schedule'])
        out = simulate(G, 2, np.zeros(n, dtype=int), p, np.random.default_rng(seed(t)), mode=t['mode'], verify=t['rep'] < 2)
        assert not out['censored']
    else:
        G, generation = runtime_graph(t['family'], t['n'], t['graph'])
        history = {key:val for key,val in t.items() if key not in ('budget','timing_rep')}
        out = timed_search(G, t['k'], seed('init', t['family'], t['n'], t['k'], t['graph'], t['initial']), seed('runtime', history), t['mode'], t['budget'])
        out.update(graph_generation_seconds=generation, end_to_end_seconds=out['elapsed']+generation)
    out.update(t); out['id'] = ident; save_json(path, out); return out


def exact_survival():
    rows = []
    for name, schedule in itertools.product(['path4', 'cycle4', 'matching_isolates'], ['uniform', 'inverse']):
        G = small_graph(name); n = len(G); states = list(itertools.product(range(2), repeat=n))
        deg = [G.degree(i) for i in G]; H = sum(d//2 for d in deg)//2
        raw = [Fraction(1) if schedule == 'uniform' else Fraction(1, d+1) for d in deg]
        p = [v/sum(raw) for v in raw]; energies = {c: sum(c[u] == c[v] for u,v in G.edges()) for c in states}
        transitions = {}
        for c in states:
            tr = []
            for i in G:
                counts = [sum(c[j] == a for j in G[i]) for a in range(2)]
                if counts[c[i]] > min(counts):
                    new = list(c); new[i] = counts.index(min(counts)); tr.append((i, tuple(new)))
            transitions[c] = tr
        surv = {c: Fraction(int(energies[c] > H)) for c in states}; initial = (0,)*n
        for t in range(101):
            rows.append(dict(graph=name, schedule=schedule, t=t, survival=float(surv[initial])))
            surv = {c: (1-sum((p[i] for i,_ in transitions[c]), Fraction(0)))*surv[c]+sum((p[i]*surv[new] for i,new in transitions[c]), Fraction(0)) if energies[c] > H else Fraction(0) for c in states}
    pd.DataFrame(rows).to_csv(ROOT/'derived'/'completion_exact_survival.csv', index=False)


def run(kind, pilot):
    tasks = list(task_specs(kind)); tasks = tasks[:12] if pilot else tasks
    proc = psutil.Process(); stop = threading.Event(); memory = []
    def monitor():
        while not stop.is_set():
            try: memory.append(proc.memory_info().rss+sum(p.memory_info().rss for p in proc.children(recursive=True) if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied): pass
            stop.wait(.1)
    thread = threading.Thread(target=monitor, daemon=True); thread.start()
    start = time.perf_counter(); workers = 1 if kind == 'runtime' else 2
    path = ROOT/'data'/f'completion_{kind}{"_pilot" if pilot else ""}.csv'
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool, path.open('w', newline='', encoding='utf8') as f:
            writer = None
            for index, row in enumerate(pool.map(run_task, tasks, chunksize=8)):
                if writer is None: writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader()
                writer.writerow(row); f.flush()
                if memory and max(memory) > 2_000_000_000: raise MemoryError('2GB sampled aggregate RSS limit')
                if index % 500 == 0: print(kind, index, len(tasks), flush=True)
    finally: stop.set(); thread.join()
    stats = dict(kind=kind, pilot=pilot, rows=len(tasks), seconds=time.perf_counter()-start, workers=workers, sample_interval_seconds=.1, aggregate_rss_max_bytes=max(memory), system_available_bytes=psutil.virtual_memory().available)
    save_json(ROOT/'derived'/f'completion_{kind}{"_pilot" if pilot else ""}_hardware.json', stats); print(stats, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('kind', choices=['common', 'survival', 'runtime', 'exact']); ap.add_argument('--pilot', action='store_true'); args = ap.parse_args()
    if args.kind == 'exact': exact_survival()
    else: run(args.kind, args.pilot)
