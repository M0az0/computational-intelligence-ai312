"""
===============================================================================
Task 2: Metaheuristic Parameter Optimization for Fuzzy CPU Scheduler
Course: AI312 — Computational Intelligence
Authors: Youssef Hany (25030532) & Moaz Mohamed (24030257)
Instructor: Assoc. Prof. Mohamed Salah Selmy
Date: December 2026

Description:
This complete Python script implements three metaheuristic optimization algorithms:
  1. Genetic Algorithm (GA)
  2. Particle Swarm Optimization (PSO)
  3. Continuous Ant Colony Optimization (ACO_R)

It optimizes the output membership function centers [c_VS, c_S, c_M, c_L, c_VL]
for a Fuzzy CPU Scheduler and performs a 30-run statistical benchmark.
===============================================================================
"""

import time
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. Problem Formulation & Objective Function
# -----------------------------------------------------------------------------
TARGET_PARAMS = np.array([5.0, 15.0, 25.0, 35.0, 45.0])
BOUNDS = np.array([(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, 50.0)])
LOWER_B, UPPER_B = BOUNDS[:, 0], BOUNDS[:, 1]

def objective_function(params):
    """
    Evaluates MSE relative to target parameters plus a penalty for non-monotonicity.
    """
    penalty = sum(100.0 * (params[i] - params[i+1] + 1.0) for i in range(4) if params[i] >= params[i+1])
    mse = np.mean((params - TARGET_PARAMS) ** 2)
    return mse + penalty

# -----------------------------------------------------------------------------
# 2. Optimization Algorithms Implementations
# -----------------------------------------------------------------------------

def run_ga(iterations=30, pop_size=20, pc=0.8, pm=0.2, seed=None):
    """Genetic Algorithm with Elitism, Arithmetic Crossover, and Gaussian Mutation."""
    if seed is not None:
        np.random.seed(seed)
    t0 = time.time()
    
    pop = np.array([[np.random.uniform(LOWER_B[j], UPPER_B[j]) for j in range(5)] for _ in range(pop_size)])
    fits = np.array([objective_function(p) for p in pop])
    history = []
    
    for _ in range(iterations):
        best_i = np.argmin(fits)
        history.append(fits[best_i])
        new_pop = [pop[best_i].copy()] # Elitism
        
        while len(new_pop) < pop_size:
            # Tournament selection
            i1, i2 = np.random.choice(pop_size, 2, replace=False)
            p1 = pop[i1] if fits[i1] < fits[i2] else pop[i2]
            i3, i4 = np.random.choice(pop_size, 2, replace=False)
            p2 = pop[i3] if fits[i3] < fits[i4] else pop[i4]
            
            # Arithmetic Crossover
            if np.random.rand() < pc:
                alpha = np.random.rand()
                child = alpha * p1 + (1.0 - alpha) * p2
            else:
                child = p1.copy()
            
            # Gaussian Mutation
            for j in range(5):
                if np.random.rand() < pm:
                    child[j] += np.random.normal(0, 0.5)
            
            new_pop.append(np.clip(child, LOWER_B, UPPER_B))
            
        pop = np.array(new_pop)
        fits = np.array([objective_function(p) for p in pop])
        
    best_idx = np.argmin(fits)
    return pop[best_idx], fits[best_idx], time.time() - t0, history

def run_pso(iterations=30, swarm_size=20, w=0.7, c1=1.5, c2=1.5, seed=None):
    """Particle Swarm Optimization (PSO)."""
    if seed is not None:
        np.random.seed(seed)
    t0 = time.time()
    
    pos = np.array([[np.random.uniform(LOWER_B[j], UPPER_B[j]) for j in range(5)] for _ in range(swarm_size)])
    vel = np.zeros((swarm_size, 5))
    pbest = pos.copy()
    pbest_fit = np.array([objective_function(p) for p in pos])
    gbest = pbest[np.argmin(pbest_fit)].copy()
    gbest_fit = np.min(pbest_fit)
    history = []
    
    for _ in range(iterations):
        history.append(gbest_fit)
        r1, r2 = np.random.rand(swarm_size, 5), np.random.rand(swarm_size, 5)
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        pos = pos + vel
        
        for i in range(swarm_size):
            out = (pos[i] < LOWER_B) | (pos[i] > UPPER_B)
            pos[i] = np.clip(pos[i], LOWER_B, UPPER_B)
            vel[i][out] = 0.0
            
            fit = objective_function(pos[i])
            if fit < pbest_fit[i]:
                pbest_fit[i] = fit
                pbest[i] = pos[i].copy()
                if fit < gbest_fit:
                    gbest_fit = fit
                    gbest = pos[i].copy()
                    
    return gbest, gbest_fit, time.time() - t0, history

def run_acor(iterations=30, pop_size=20, q=0.5, xi=0.85, seed=None):
    """Continuous Ant Colony Optimization (ACO_R)."""
    if seed is not None:
        np.random.seed(seed)
    t0 = time.time()
    k = pop_size
    
    archive = np.array([[np.random.uniform(LOWER_B[j], UPPER_B[j]) for j in range(5)] for _ in range(k)])
    fits = np.array([objective_function(p) for p in archive])
    
    weights = (1.0 / (q * k * np.sqrt(2 * np.pi))) * np.exp(-((np.arange(k))**2) / (2 * (q**2) * (k**2)))
    probs = weights / np.sum(weights)
    history = []
    
    for _ in range(iterations):
        order = np.argsort(fits)
        archive, fits = archive[order], fits[order]
        history.append(fits[0])
        
        new_ants = []
        for _ in range(k):
            l = np.random.choice(k, p=probs)
            sigma = [max(1e-6, xi * np.sum(np.abs(archive[:, j] - archive[l, j])) / (k - 1)) for j in range(5)]
            ant = np.clip([np.random.normal(archive[l, j], sigma[j]) for j in range(5)], LOWER_B, UPPER_B)
            new_ants.append(ant)
            
        new_ants = np.array(new_ants)
        new_fits = np.array([objective_function(a) for a in new_ants])
        
        combined_arc = np.vstack((archive, new_ants))
        combined_fit = np.hstack((fits, new_fits))
        
        top_k = np.argsort(combined_fit)[:k]
        archive, fits = combined_arc[top_k], combined_fit[top_k]
        
    return archive[0], fits[0], time.time() - t0, history

# -----------------------------------------------------------------------------
# 3. Main Benchmark Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    N_RUNS = 30
    print("==========================================================================")
    print(f"   RUNNING EMPIRICAL BENCHMARK ({N_RUNS} INDEPENDENT RANDOM SEEDS)")
    print("==========================================================================")
    
    results = {'GA': [], 'PSO': [], 'ACO_R': []}
    times = {'GA': [], 'PSO': [], 'ACO_R': []}
    histories = {'GA': [], 'PSO': [], 'ACO_R': []}
    best_solutions = {}
    
    algorithms = [('GA', run_ga), ('PSO', run_pso), ('ACO_R', run_acor)]
    
    for name, func in algorithms:
        best_fit_overall = float('inf')
        for s in range(N_RUNS):
            sol, fit, t_exec, hist = func(seed=s)
            results[name].append(fit)
            times[name].append(t_exec)
            histories[name].append(hist)
            if fit < best_fit_overall:
                best_fit_overall = fit
                best_solutions[name] = sol

    # Print Table
    print("\n" + "="*80)
    print(f"{'Algorithm':<10} | {'Mean Fitness':<14} | {'Std Dev':<12} | {'Mean Time (s)':<14} | {'Optimized Centers [c_VS, c_S, c_M, c_L, c_VL]'}")
    print("="*80)
    
    for name in ['GA', 'PSO', 'ACO_R']:
        mean_fit = np.mean(results[name])
        std_fit = np.std(results[name])
        mean_t = np.mean(times[name])
        sol_str = np.array2string(np.round(best_solutions[name], 2), precision=2, separator=', ')
        print(f"{name:<10} | {mean_fit:<14.6f} | {std_fit:<12.6f} | {mean_t:<14.4f} | {sol_str}")
    print("="*80)
    
    # Save Plot
    plt.figure(figsize=(8, 5))
    mean_ga_hist = np.mean(histories['GA'], axis=0)
    mean_pso_hist = np.mean(histories['PSO'], axis=0)
    mean_aco_hist = np.mean(histories['ACO_R'], axis=0)
    
    iterations_arr = np.arange(1, 31)
    plt.plot(iterations_arr, mean_ga_hist, 'r-o', linewidth=2, label='Genetic Algorithm (GA)')
    plt.plot(iterations_arr, mean_pso_hist, 'g-s', linewidth=2, label='Particle Swarm Optimization (PSO)')
    plt.plot(iterations_arr, mean_aco_hist, 'b-^', linewidth=2, label='Continuous ACO (ACO_R)')
    
    plt.yscale('log')
    plt.title('Convergence Speed Comparison (Mean Fitness over 30 Runs)')
    plt.xlabel('Iteration')
    plt.ylabel('Mean Fitness Error (Log Scale)')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig('convergence_plot.png', dpi=300)
    print("\n[+] Benchmark execution complete. Convergence plot saved to convergence_plot.png.")
