"""
Pipe-network GA Optimiser  ·  v3 (The Extinction Edition)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MAJOR UPGRADES
  • Uniform Crossover (Prevents slicing valid pipe maps in half)
  • Asteroid Impact (Nukes stagnant populations, heavily mutates the elite)
  • Anti-Cloning (Replaces failed mutations with fresh blood, not clones)
  • Steepest Ascent Hill Climbing (Exhaustively micro-polishes the GA's best result)
"""

from __future__ import annotations
import os
import sys
import warnings
import tempfile
import multiprocessing as _mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")

# ── Constants ───────────────────────────────────────────────────────────────────
INP_FILE   = os.path.abspath("pipe_network.inp")
PIPES      = [f"p{i}" for i in range(1, 25)]
DIAMETERS  = [7.1, 3.7, 0.001]
ROUGHNESS  = 0.006
TANK_PIPES = ["pt1", "pt2", "pt3"]
N          = len(PIPES)
K          = len(DIAMETERS)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  WORKER PROCESS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_wn = None

def _worker_init(inp_path: str) -> None:
    global _wn
    import wntr
    warnings.filterwarnings("ignore")
    _wn = wntr.network.WaterNetworkModel(inp_path)
    private_dir = tempfile.mkdtemp(prefix=f"wntr_pid{os.getpid()}_")
    os.chdir(private_dir)

def _worker_eval(chromosome: tuple) -> tuple[float, dict]:
    import wntr
    wn = _wn
    for pipe_id, allele in zip(PIPES, chromosome):
        lnk = wn.get_link(pipe_id)
        lnk.diameter  = DIAMETERS[allele] / 1000.0
        lnk.roughness = ROUGHNESS / 1000.0

    try:
        results = wntr.sim.EpanetSimulator(wn).run_sim()
        raw     = results.link["flowrate"].iloc[0]
        flows   = {tp: float(abs(raw[tp])) * 1000.0 for tp in TANK_PIPES}
    except Exception:
        flows = {tp: 0.0 for tp in TANK_PIPES}

    qa, qb, qc = sorted(flows.values())
    penalty     = 2 * qc - qb - qa
    total_flow  = qa + qb + qc
    if total_flow < 0.065:
        penalty += (0.065 - total_flow) * 100.0
    return round(penalty, 8), flows

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  VALIDITY CHECKING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_BASE_WN, _JUNCTIONS = None, None

def _get_base_wn():
    global _BASE_WN, _JUNCTIONS
    if _BASE_WN is None:
        import wntr
        _BASE_WN   = wntr.network.WaterNetworkModel(INP_FILE)
        _JUNCTIONS = list(_BASE_WN.junction_name_list)
    return _BASE_WN, _JUNCTIONS

def _build_graph(chromosome: tuple) -> dict[str, set]:
    base_wn, _ = _get_base_wn()
    adj: dict[str, set] = {}
    for pipe_id, allele in zip(PIPES, chromosome):
        if DIAMETERS[allele] < 0.01: continue
        lnk = base_wn.get_link(pipe_id)
        a, b = lnk.start_node_name, lnk.end_node_name
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    for pipe_id in ("Main", "pt1", "pt2", "pt3"):
        lnk = base_wn.get_link(pipe_id)
        a, b = lnk.start_node_name, lnk.end_node_name
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj

def _bfs_reachable(adj: dict, source: str, target: str) -> bool:
    if source == target: return True
    visited, stack = {source}, [source]
    while stack:
        node = stack.pop()
        for nb in adj.get(node, ()):
            if nb == target: return True
            if nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return False

def is_valid(chromosome: tuple) -> bool:
    if sum(1 for allele in chromosome if DIAMETERS[allele] < 0.01) > 6:
        return False
    _, junctions = _get_base_wn()
    adj = _build_graph(chromosome)
    for jn in junctions:
        if len(adj.get(jn, set())) < 2: return False
    for tank in ("Tank1", "Tank2", "Tank3"):
        if not _bfs_reachable(adj, "Source", tank): return False
    return True

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GENETIC ALGORITHM & LOCAL SEARCH
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def genetic_algorithm(
    pop_size: int = 300, generations: int = 1000, n_workers: int = None, seed: int = 42
) -> tuple[float, dict, dict]:
    rng, n_workers = np.random.default_rng(seed), n_workers or max(1, _mp.cpu_count())
    cache: dict[tuple, tuple[float, dict]] = {}
    print(f"  Workers : {n_workers} parallel EPANET processes\n  Pop size: {pop_size}   Generations: {generations}\n")

    def rand_chrom() -> tuple:
        for _ in range(2000):
            c = tuple(int(x) for x in rng.integers(0, K, N))
            if is_valid(c): return c
        return tuple([0] * N)

    def tournament(pop: np.ndarray, fits: list[float], k: int = 3) -> np.ndarray:
        idx = rng.choice(len(pop), k, replace=False)
        return pop[idx[np.argmin([fits[i] for i in idx])]].copy()

    def uniform_crossover(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = rng.random(N) < 0.5
        c1, c2 = a.copy(), b.copy()
        c1[mask], c2[mask] = b[mask], a[mask]
        return c1, c2

    def mutate(c: np.ndarray, rate: float) -> np.ndarray:
        c, mask = c.copy(), rng.random(N) < rate
        if mask.any(): c[mask] = rng.integers(0, K, int(mask.sum()))
        return c

    def eval_batch(pool: ProcessPoolExecutor, chroms: list[tuple]) -> None:
        uncached = [c for c in chroms if c not in cache]
        if uncached:
            results = pool.map(_worker_eval, uncached, chunksize=1)
            for chrom, result in zip(uncached, results):
                cache[chrom] = result

    pop, mut_rate, stagnation = np.array([rand_chrom() for _ in range(pop_size)]), 0.05, 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(INP_FILE,)) as pool:
        eval_batch(pool, [tuple(c) for c in pop])
        fits = [cache[tuple(c)][0] for c in pop]
        best_idx = int(np.argmin(fits))
        best_p, best_chrom, best_flows = fits[best_idx], pop[best_idx].copy(), cache[tuple(pop[best_idx])][1]
        print(f"  [GA] gen   0  P={best_p:.8f}  Q1={best_flows['pt1']:.5f}  Q2={best_flows['pt2']:.5f}  Q3={best_flows['pt3']:.5f}")

        try:
            for gen in range(1, generations + 1):
                new_pop = [pop[i].copy() for i in np.argsort(fits)[:2]] # Keep top 2 elite safely
                
                while len(new_pop) < pop_size:
                    p1, p2 = tournament(pop, fits), tournament(pop, fits)
                    c1, c2 = uniform_crossover(p1, p2) # <-- Fix 1
                    
                    for child in (c1, c2):
                        if len(new_pop) >= pop_size: break
                        placed = False
                        for _ in range(10):
                            candidate = mutate(child, mut_rate)
                            if is_valid(tuple(candidate)):
                                new_pop.append(candidate)
                                placed = True
                                break
                        
                        if not placed:
                            new_pop.append(np.array(rand_chrom())) # <-- Fix 3 (Stop cloning)
                
                pop = np.array(new_pop)
                eval_batch(pool, [tuple(c) for c in pop])
                fits = [cache[tuple(c)][0] for c in pop]
                gen_best = min(fits)

                if gen_best < best_p:
                    best_p, best_idx = gen_best, int(np.argmin(fits))
                    best_chrom, best_flows = pop[best_idx].copy(), cache[tuple(pop[best_idx])][1]
                    stagnation = 0
                    print(f"  [GA] gen {gen:3d}  P={best_p:.8f}  Q1={best_flows['pt1']:.5f}  Q2={best_flows['pt2']:.5f}  Q3={best_flows['pt3']:.5f}")
                else:
                    stagnation += 1
                    if gen % 10 == 0: print(f"  [GA] gen {gen:3d}  P={best_p:.8f}  (stagnant {stagnation} gens)")

                # <-- Fix 2: Asteroid Impact
                if stagnation >= 20:
                    survivors = [best_chrom.copy()] 
                    while len(survivors) < pop_size:
                        if rng.random() < 0.5:
                            survivors.append(np.array(rand_chrom()))
                        else:
                            placed_mut = False
                            for _ in range(10):
                                mutant = mutate(best_chrom, rate=rng.uniform(0.15, 0.30)) # Heavy radiation mutation
                                if is_valid(tuple(mutant)):
                                    survivors.append(mutant)
                                    placed_mut = True
                                    break
                            if not placed_mut:
                                survivors.append(np.array(rand_chrom()))
                    
                    pop, stagnation = np.array(survivors), 0
                    eval_batch(pool, [tuple(c) for c in pop])
                    fits = [cache[tuple(c)][0] for c in pop]
                    print(f"  [GA] gen {gen:3d}  *** ASTEROID IMPACT ***  (Nuked pop, kept 1)")
                    
        except KeyboardInterrupt:
            print("\n  [!] GA Interrupted by user. Proceeding to Local Search...")

        # <-- Local Search / Hill Climbing (Exhaustively test single pipe swaps)
        print("\n=== Local Search (Steepest Ascent Hill Climbing) ===")
        print("  Checking all 1-pipe neighbor permutations to guarantee local optimum...")
        try:
            improved = True
            steps = 0
            while improved:
                improved = False
                neighbors = []
                # Generate all valid 1-pipe changes
                for i in range(N):
                    for val in range(K):
                        if val != best_chrom[i]:
                            neighbor = best_chrom.copy()
                            neighbor[i] = val
                            if is_valid(tuple(neighbor)):
                                neighbors.append(tuple(neighbor))
                
                # Evaluate all neighbors in parallel
                eval_batch(pool, neighbors)
                
                # Check if the BEST neighbor beats our current best
                best_neighbor = None
                best_n_fit = best_p
                for n_chrom in neighbors:
                    n_fit, n_flows = cache[n_chrom]
                    if n_fit < best_n_fit:
                        best_n_fit = n_fit
                        best_neighbor = n_chrom
                        
                if best_neighbor is not None:
                    best_p = best_n_fit
                    best_chrom = np.array(best_neighbor)
                    best_flows = cache[best_neighbor][1]
                    improved = True
                    steps += 1
                    print(f"  [HC] step {steps:2d}  P={best_p:.8f}  Q1={best_flows['pt1']:.5f}  Q2={best_flows['pt2']:.5f}  Q3={best_flows['pt3']:.5f}")
            
            if steps == 0:
                print("  [HC] Already at discrete optimum. No 1-pipe change improves fitness.")
            else:
                print(f"  [HC] Finished after {steps} improvement steps.")
        except KeyboardInterrupt:
            print("\n  [!] Local Search Interrupted by user.")

    best_map = {p: DIAMETERS[i] for p, i in zip(PIPES, best_chrom)}
    return best_p, best_map, best_flows

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if __name__ == "__main__":
    _mp.freeze_support()
    
    overall_best_p = float('inf')
    overall_best_map = None
    overall_best_flows = None

    print("=== STARTING OVERNIGHT MEGA-SEARCH (10 RUNS) ===")
    
    for run in range(1, 3):
        print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"  STARTING RUN {run} OF 2")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        
        # Use a different random seed for every run so it explores a completely new area of the map
        best_p, best_map, best_flows = genetic_algorithm(pop_size=200, generations=300, seed=run*42)
        
        if best_p < overall_best_p:
            overall_best_p = best_p
            overall_best_map = best_map
            overall_best_flows = best_flows
            print(f"\n  *** NEW GLOBAL BEST FOUND ON RUN {run}: {best_p:.8f} ***")

    print("\n\n========================================================")
    print("=== FINAL OVERNIGHT CHAMPION ===")
    print("========================================================")
    print(f"  Penalty : {overall_best_p:.8f}")
    LABELS = {7.1: "LARGE  (7.1 mm)", 3.7: "small  (3.7 mm)", 0.001: "CLOSED (0.001 mm)"}
    for tp, name in zip(TANK_PIPES, ["Tank1", "Tank2", "Tank3"]):
        print(f"  {name} ({tp}): {overall_best_flows[tp]:.6f} L/s")
    print("\n  Pipe configuration (p1–p24):")
    for pipe in PIPES: print(f"    {pipe:4s}: {LABELS[overall_best_map[pipe]]}")