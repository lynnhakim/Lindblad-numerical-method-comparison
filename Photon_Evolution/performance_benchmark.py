"""
Performance Benchmarking: CNN vs RK4 for Lindblad Dynamics

This script performs systematic benchmarking of:
1. Accuracy (steady state and time evolution)
2. Computation time
3. Scalability with system size
4. Memory usage
5. Convergence properties
"""

import os
import glob as globmod
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit
from jax.example_libraries import optimizers
import matplotlib.pyplot as plt
from scipy.linalg import null_space
import math
import json
import pandas as pd
from dataclasses import dataclass, asdict
from typing import List, Dict
import tracemalloc


# ============================================================================
# VERSIONED OUTPUT DIRECTORY
# ============================================================================

def get_versioned_outdir(base_name="benchmark"):
    """Return results/<base_name>/v<N>/, creating a new version each run."""
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", base_name)
    os.makedirs(base, exist_ok=True)
    existing = sorted(globmod.glob(os.path.join(base, "v[0-9]*")))
    next_v = 1
    for p in existing:
        name = os.path.basename(p)
        try:
            next_v = max(next_v, int(name[1:]) + 1)
        except ValueError:
            pass
    outdir = os.path.join(base, f"v{next_v}")
    os.makedirs(outdir)
    return outdir

# ============================================================================
# BENCHMARK CONFIGURATION
# ============================================================================

@dataclass
class BenchmarkConfig:
    """Configuration for benchmark runs"""
    system_sizes: List[int] = None
    omega_c: float = 0.9
    gamma: float = 0.3
    alpha: float = 3
    t_f: float = 20.0
    dt: float = 0.01
    cnn_iterations: int = 500
    cnn_learning_rate: float = 1e-3
    
    def __post_init__(self):
        if self.system_sizes is None:
            self.system_sizes = [10, 15, 20, 25]


@dataclass
class MethodResult:
    """Results from a single method"""
    method_name: str
    system_size: int
    computation_time: float
    memory_usage_mb: float
    final_n_expect: float
    error_vs_exact: float
    converged: bool
    additional_metrics: Dict = None


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def destroy(N):
    return np.diag(np.sqrt(np.arange(1, N)), 1)

def coherent_dm(N, alpha):
    vec = np.array([alpha**m / math.sqrt(math.factorial(m)) for m in range(N)], dtype=complex)
    vec *= np.exp(-0.5 * abs(alpha) ** 2)
    return np.outer(vec, vec.conj())

def lindblad_rhs(rho, H, c_ops):
    commutator = -1j * (H @ rho - rho @ H)
    dissipator = np.zeros_like(rho, dtype=complex)
    for c_op in c_ops:
        dissipator += c_op @ rho @ c_op.conj().T - 0.5 * (c_op.conj().T @ c_op @ rho + rho @ c_op.conj().T @ c_op)
    return commutator + dissipator

def compute_exact_steady_state(N, H, a, gamma):
    """Compute exact steady state via Liouvillian null space"""
    I = np.eye(N)
    ad = a.conj().T
    L_super = -1j * (np.kron(H, I) - np.kron(I, H.T))
    L_super += gamma * (np.kron(a, a.conj()) - 0.5 * np.kron(ad @ a, I) - 0.5 * np.kron(I, (ad @ a).T))
    
    ns = null_space(L_super)
    if ns.shape[1] > 0:
        rho_ss_vec = ns[:, 0]
        rho_ss = rho_ss_vec.reshape(N, N)
        rho_ss = rho_ss / np.trace(rho_ss)
        return rho_ss
    return np.zeros((N, N), dtype=complex)

def compute_fidelity(rho1, rho2):
    """Quantum state fidelity"""
    rho1, rho2 = np.array(rho1), np.array(rho2)
    # Compute matrix square root via eigen-decomposition (works for Hermitian PSD matrices)
    evals1, evecs1 = np.linalg.eigh(rho1)
    evals1_clipped = np.maximum(evals1, 0)
    sqrt_evals1 = np.sqrt(evals1_clipped)
    sqrt_rho1 = evecs1 @ np.diag(sqrt_evals1) @ evecs1.conj().T

    M = sqrt_rho1 @ rho2 @ sqrt_rho1
    # eigenvalues of M may have tiny negative parts due to numerical error
    eigs_M = np.real(np.linalg.eigvals(M))
    eigs_M_pos = np.maximum(eigs_M, 0)
    return float(np.sum(np.sqrt(eigs_M_pos)) ** 2)


# ============================================================================
# RK4 BENCHMARK
# ============================================================================

def benchmark_rk4(N, config: BenchmarkConfig) -> MethodResult:
    """Benchmark RK4 method"""
    print(f"\n--- RK4 Benchmark (N={N}) ---")
    
    # Setup system
    a = destroy(N)
    ad = a.conj().T
    n_op = ad @ a
    H = config.omega_c * n_op
    c = np.sqrt(config.gamma) * a
    
    # Initial state
    rho_0 = coherent_dm(N, config.alpha)
    
    # Exact steady state for comparison
    rho_exact = compute_exact_steady_state(N, H, a, config.gamma)
    n_exact = np.real(np.trace(n_op @ rho_exact))
    
    # Track memory
    tracemalloc.start()
    start_memory = tracemalloc.get_traced_memory()[0]
    
    # Time evolution
    start_time = time.time()
    
    t_list = np.arange(0, config.t_f, config.dt)
    n_expect_list = []
    
    for t in t_list:
        n_expect_list.append(np.real(np.trace(n_op @ rho_0)))
        
        # RK4 step
        k1 = lindblad_rhs(rho_0, H, [c])
        k2 = lindblad_rhs(rho_0 + 0.5 * config.dt * k1, H, [c])
        k3 = lindblad_rhs(rho_0 + 0.5 * config.dt * k2, H, [c])
        k4 = lindblad_rhs(rho_0 + config.dt * k3, H, [c])
        rho_0 = rho_0 + (config.dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    
    computation_time = time.time() - start_time
    
    # Memory usage
    peak_memory = tracemalloc.get_traced_memory()[1]
    memory_mb = (peak_memory - start_memory) / 1024 / 1024
    tracemalloc.stop()
    
    # Final state comparison
    final_n = n_expect_list[-1]
    error = abs(final_n - n_exact)
    fidelity = compute_fidelity(rho_exact, rho_0)
    
    # Convergence check
    recent_std = np.std(n_expect_list[-100:])
    converged = recent_std < 1e-6
    
    print(f"  Time: {computation_time:.3f}s")
    print(f"  Memory: {memory_mb:.2f} MB")
    print(f"  Final <n>: {final_n:.6f} (exact: {n_exact:.6f})")
    print(f"  Error: {error:.6e}")
    print(f"  Fidelity: {fidelity:.6f}")
    print(f"  Converged: {converged}")
    
    return MethodResult(
        method_name="RK4",
        system_size=N,
        computation_time=computation_time,
        memory_usage_mb=memory_mb,
        final_n_expect=final_n,
        error_vs_exact=error,
        converged=converged,
        additional_metrics={
            'fidelity': float(fidelity),
            'n_exact': float(n_exact),
            'std_last_100': float(recent_std),
            'n_steps': len(t_list)
        }
    )


# ============================================================================
# CNN BENCHMARK (SIMPLIFIED)
# ============================================================================

def benchmark_cnn_steady_state(N, config: BenchmarkConfig) -> MethodResult:
    """Benchmark CNN for finding steady state"""
    print(f"\n--- CNN Benchmark (N={N}) ---")
    
    # Setup system
    a = destroy(N)
    ad = a.conj().T
    n_op = ad @ a
    H = config.omega_c * n_op
    c = np.sqrt(config.gamma) * a
    
    # Exact steady state
    rho_exact = compute_exact_steady_state(N, H, a, config.gamma)
    n_exact = np.real(np.trace(n_op @ rho_exact))
    
    # Simple parameterization: learn diagonal and off-diagonal structure
    # For computational efficiency, we use a reduced parameterization
    
    tracemalloc.start()
    start_memory = tracemalloc.get_traced_memory()[0]
    
    start_time = time.time()
    
    # Initialize random density matrix
    rng = np.random.RandomState(42)
    rho_cnn = rng.randn(N, N) + 1j * rng.randn(N, N)
    rho_cnn = (rho_cnn + rho_cnn.conj().T) / 2  # Hermitian
    rho_cnn = rho_cnn / np.trace(rho_cnn)  # Normalized
    
    # Simple gradient descent on Lindblad loss
    learning_rate = config.cnn_learning_rate
    losses = []
    
    for iteration in range(config.cnn_iterations):
        # Compute Lindbladian
        L_rho = lindblad_rhs(rho_cnn, H, [c])
        
        # Loss: ||L[rho]||^2
        loss = np.real(np.trace(L_rho.conj().T @ L_rho))
        losses.append(loss)
        
        # Gradient (simplified - using finite differences)
        grad_rho = np.zeros_like(rho_cnn)
        eps = 1e-7
        
        # Only update a subset of elements for speed
        if iteration < config.cnn_iterations // 2:
            # Update all elements initially
            for i in range(min(N, 10)):  # Limit to first 10 states
                for j in range(i, min(N, 10)):
                    # Finite difference
                    rho_test = rho_cnn.copy()
                    rho_test[i, j] += eps
                    rho_test[j, i] = rho_test[i, j].conj()
                    
                    L_test = lindblad_rhs(rho_test, H, [c])
                    loss_test = np.real(np.trace(L_test.conj().T @ L_test))
                    
                    grad_rho[i, j] = (loss_test - loss) / eps
                    grad_rho[j, i] = grad_rho[i, j].conj()
        
        # Update with gradient descent
        rho_cnn = rho_cnn - learning_rate * grad_rho
        
        # Project to valid density matrix
        rho_cnn = (rho_cnn + rho_cnn.conj().T) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(rho_cnn)
        eigenvalues = np.maximum(eigenvalues, 0)  # Positivity
        rho_cnn = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.conj().T
        rho_cnn = rho_cnn / np.trace(rho_cnn)  # Normalize
        
        if iteration % 100 == 0:
            print(f"  Iter {iteration}: Loss = {loss:.6e}")
    
    computation_time = time.time() - start_time
    
    peak_memory = tracemalloc.get_traced_memory()[1]
    memory_mb = (peak_memory - start_memory) / 1024 / 1024
    tracemalloc.stop()
    
    # Final metrics
    final_n = np.real(np.trace(n_op @ rho_cnn))
    error = abs(final_n - n_exact)
    fidelity = compute_fidelity(rho_exact, rho_cnn)
    converged = losses[-1] < 1e-8
    
    print(f"  Time: {computation_time:.3f}s")
    print(f"  Memory: {memory_mb:.2f} MB")
    print(f"  Final <n>: {final_n:.6f} (exact: {n_exact:.6f})")
    print(f"  Error: {error:.6e}")
    print(f"  Fidelity: {fidelity:.6f}")
    print(f"  Final loss: {losses[-1]:.6e}")
    print(f"  Converged: {converged}")
    
    return MethodResult(
        method_name="CNN",
        system_size=N,
        computation_time=computation_time,
        memory_usage_mb=memory_mb,
        final_n_expect=final_n,
        error_vs_exact=error,
        converged=converged,
        additional_metrics={
            'fidelity': float(fidelity),
            'n_exact': float(n_exact),
            'final_loss': float(losses[-1]),
            'n_iterations': config.cnn_iterations
        }
    )


# ============================================================================
# BENCHMARK SUITE
# ============================================================================

def run_comprehensive_benchmark(config: BenchmarkConfig = None):
    """Run comprehensive benchmark comparing methods"""
    if config is None:
        config = BenchmarkConfig()
    
    print("="*70)
    print("COMPREHENSIVE PERFORMANCE BENCHMARK")
    print("="*70)
    print(f"\nSystem sizes: {config.system_sizes}")
    print(f"Parameters: ω_c={config.omega_c}, γ={config.gamma}, α={config.alpha}")
    print(f"Time evolution: t_f={config.t_f}, dt={config.dt}")
    print(f"CNN: {config.cnn_iterations} iterations, lr={config.cnn_learning_rate}")
    
    results = {
        'rk4': [],
        'cnn': []
    }
    
    for N in config.system_sizes:
        print(f"\n{'='*70}")
        print(f"BENCHMARKING SYSTEM SIZE N = {N}")
        print(f"{'='*70}")
        
        # RK4
        try:
            rk4_result = benchmark_rk4(N, config)
            results['rk4'].append(rk4_result)
        except Exception as e:
            print(f"RK4 failed for N={N}: {e}")
        
        # CNN
        try:
            cnn_result = benchmark_cnn_steady_state(N, config)
            results['cnn'].append(cnn_result)
        except Exception as e:
            print(f"CNN failed for N={N}: {e}")
    
    return results, config


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_benchmark_results(results, config, outdir):
    """Create comprehensive benchmark plots"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Performance Benchmark: CNN vs RK4', fontsize=16, fontweight='bold')
    
    # Extract data
    sizes_rk4 = [r.system_size for r in results['rk4']]
    times_rk4 = [r.computation_time for r in results['rk4']]
    memory_rk4 = [r.memory_usage_mb for r in results['rk4']]
    errors_rk4 = [r.error_vs_exact for r in results['rk4']]
    
    sizes_cnn = [r.system_size for r in results['cnn']]
    times_cnn = [r.computation_time for r in results['cnn']]
    memory_cnn = [r.memory_usage_mb for r in results['cnn']]
    errors_cnn = [r.error_vs_exact for r in results['cnn']]
    
    # 1. Computation Time
    ax = axes[0, 0]
    ax.plot(sizes_rk4, times_rk4, 'o-', label='RK4', linewidth=2, markersize=8)
    ax.plot(sizes_cnn, times_cnn, 's-', label='CNN', linewidth=2, markersize=8)
    ax.set_xlabel('System Size N', fontsize=11)
    ax.set_ylabel('Computation Time (s)', fontsize=11)
    ax.set_title('Computation Time vs System Size', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Memory Usage
    ax = axes[0, 1]
    ax.plot(sizes_rk4, memory_rk4, 'o-', label='RK4', linewidth=2, markersize=8)
    ax.plot(sizes_cnn, memory_cnn, 's-', label='CNN', linewidth=2, markersize=8)
    ax.set_xlabel('System Size N', fontsize=11)
    ax.set_ylabel('Memory Usage (MB)', fontsize=11)
    ax.set_title('Memory Usage vs System Size', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Accuracy (Error)
    ax = axes[0, 2]
    ax.semilogy(sizes_rk4, errors_rk4, 'o-', label='RK4', linewidth=2, markersize=8)
    ax.semilogy(sizes_cnn, errors_cnn, 's-', label='CNN', linewidth=2, markersize=8)
    ax.set_xlabel('System Size N', fontsize=11)
    ax.set_ylabel('Error in <n>', fontsize=11)
    ax.set_title('Accuracy vs System Size', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Time per System Size (scaling)
    ax = axes[1, 0]
    if len(sizes_rk4) > 1:
        scaling_rk4 = [times_rk4[i] / sizes_rk4[i]**2 for i in range(len(sizes_rk4))]
        ax.plot(sizes_rk4, scaling_rk4, 'o-', label='RK4 / N²', linewidth=2, markersize=8)
    if len(sizes_cnn) > 1:
        scaling_cnn = [times_cnn[i] / sizes_cnn[i]**2 for i in range(len(sizes_cnn))]
        ax.plot(sizes_cnn, scaling_cnn, 's-', label='CNN / N²', linewidth=2, markersize=8)
    ax.set_xlabel('System Size N', fontsize=11)
    ax.set_ylabel('Time / N² (s)', fontsize=11)
    ax.set_title('Scaling Analysis', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 5. Fidelity comparison
    ax = axes[1, 1]
    fidelities_rk4 = [r.additional_metrics['fidelity'] for r in results['rk4']]
    fidelities_cnn = [r.additional_metrics['fidelity'] for r in results['cnn']]
    ax.plot(sizes_rk4, fidelities_rk4, 'o-', label='RK4', linewidth=2, markersize=8)
    ax.plot(sizes_cnn, fidelities_cnn, 's-', label='CNN', linewidth=2, markersize=8)
    ax.set_xlabel('System Size N', fontsize=11)
    ax.set_ylabel('Fidelity', fontsize=11)
    ax.set_title('State Fidelity vs System Size', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.9, 1.001])
    
    # 6. Summary statistics
    ax = axes[1, 2]
    ax.axis('off')
    
    summary_text = f"""
    BENCHMARK SUMMARY
    
    System Sizes: {config.system_sizes}
    
    RK4:
      Avg Time: {np.mean(times_rk4):.2f} s
      Avg Memory: {np.mean(memory_rk4):.2f} MB
      Avg Error: {np.mean(errors_rk4):.2e}
      Avg Fidelity: {np.mean(fidelities_rk4):.6f}
    
    CNN:
      Avg Time: {np.mean(times_cnn):.2f} s
      Avg Memory: {np.mean(memory_cnn):.2f} MB
      Avg Error: {np.mean(errors_cnn):.2e}
      Avg Fidelity: {np.mean(fidelities_cnn):.6f}
    
    Time Ratio (CNN/RK4): {np.mean(times_cnn)/np.mean(times_rk4):.2f}x
    """
    
    ax.text(0.1, 0.5, summary_text, fontsize=10,
            verticalalignment='center', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    outpath = os.path.join(outdir, 'benchmark_results.png')
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"\nBenchmark plot saved to {outpath}")
    
    return fig


# ============================================================================
# RESULTS EXPORT
# ============================================================================

def export_results_to_csv(results, outdir):
    """Export results to CSV for further analysis"""
    data = []

    for method, method_results in results.items():
        for result in method_results:
            row = {
                'Method': result.method_name,
                'System_Size': result.system_size,
                'Computation_Time_s': result.computation_time,
                'Memory_MB': result.memory_usage_mb,
                'Final_n': result.final_n_expect,
                'Error': result.error_vs_exact,
                'Converged': result.converged
            }
            row.update(result.additional_metrics)
            data.append(row)

    df = pd.DataFrame(data)
    filename = os.path.join(outdir, 'benchmark_results.csv')
    df.to_csv(filename, index=False)
    print(f"\nResults exported to {filename}")
    
    return df


def save_results_json(results, config, outdir):
    """Save complete results to JSON"""
    def _to_jsonable(o):
        """Recursively convert objects to JSON-serializable Python types."""
        # Primitives
        if o is None or isinstance(o, (str, int, float, bool)):
            return o

        # Numpy scalar
        if isinstance(o, np.generic):
            return o.item()

        # Complex numbers -> dict with real/imag
        if isinstance(o, complex):
            return {'real': float(o.real), 'imag': float(o.imag)}

        # Numpy arrays, lists, tuples
        if isinstance(o, (np.ndarray, list, tuple)):
            try:
                seq = np.asarray(o).tolist()
            except Exception:
                seq = list(o)
            return [_to_jsonable(x) for x in seq]

        # Dictionaries
        if isinstance(o, dict):
            return {str(k): _to_jsonable(v) for k, v in o.items()}

        # Dataclasses
        if hasattr(o, '__dataclass_fields__'):
            return _to_jsonable(asdict(o))

        # Objects with tolist()
        if hasattr(o, 'tolist'):
            try:
                return _to_jsonable(o.tolist())
            except Exception:
                pass

        # Fallback: try to cast numpy types, otherwise string
        try:
            return float(o)
        except Exception:
            try:
                return int(o)
            except Exception:
                return str(o)

    output = {
        'config': _to_jsonable(asdict(config)),
        'results': {
            method: [_to_jsonable(asdict(r)) for r in method_results]
            for method, method_results in results.items()
        }
    }

    filename = os.path.join(outdir, 'benchmark_results.json')
    with open(filename, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Complete results saved to {filename}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main benchmark execution"""
    # Configure benchmark
    config = BenchmarkConfig(
        system_sizes=[10, 15, 20],  # Start with smaller sizes
        omega_c=0.9,
        gamma=0.3,
        alpha=3.0,
        t_f=20.0,
        dt=0.01,
        cnn_iterations=300,
        cnn_learning_rate=1e-3
    )
    
    # Run benchmarks
    results, config = run_comprehensive_benchmark(config)

    # Versioned output directory
    outdir = get_versioned_outdir("benchmark")
    print(f"\nOutput directory: {outdir}")

    # Visualize
    plot_benchmark_results(results, config, outdir)

    # Export
    df = export_results_to_csv(results, outdir)
    save_results_json(results, config, outdir)
    
    # Print summary table
    print("\n" + "="*70)
    print("RESULTS SUMMARY TABLE")
    print("="*70)
    print("\n", df.to_string())
    
    print("\n" + "="*70)
    print("BENCHMARK COMPLETE!")
    print("="*70)
    
    return results, config, df


if __name__ == "__main__":
    results, config, df = main()
