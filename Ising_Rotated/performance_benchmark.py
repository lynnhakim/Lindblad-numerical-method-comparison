"""
Performance Benchmarking: ED vs RK4 (vs CNN) for Lindblad Dynamics
Dissipative Rotated 1D TFI Model

Sweeps over system sizes L = {4, 6, 8} and measures for each method:
  1. Computation time
  2. Memory usage
  3. Residual  ||L[rho]||_F
  4. Fidelity  F(rho_ED, rho_method)
  5. Trace distance  1/2 Tr|rho_ED - rho|
  6. Observables  <sx>, <sz>
  7. Convergence (RK4)

For L=8: also includes the pre-trained CNN if cnn_rho_L8.npy is present.

Model parameters (match ed_rk4_cnn_comparison.py exactly):
  gp=-0.25, Vp=-2.0  →  h=-0.125, J=-0.5, gamma=1.0
"""

import os, sys, time, json, tracemalloc, glob as globmod
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import matplotlib
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Model parameters  (must match CNN training)
# ─────────────────────────────────────────────────────────────────────────────
gp    = -0.25
Vp    = -2.0
h     = gp / 2.0    # = -0.125
J     = Vp / 4.0    # = -0.5
gamma = 1.0

CNN_RHO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn_rho_L8.npy")


def get_versioned_outdir(base_name):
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

# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BenchmarkConfig:
    system_sizes: List[int]  = field(default_factory=lambda: [4, 6, 8])
    h:     float = h
    J:     float = J
    gamma: float = gamma
    rk4_dt:    float = 0.05
    rk4_t_max: float = 150.0
    rk4_tol:   float = 1e-8


@dataclass
class MethodResult:
    method_name:      str
    system_size:      int        # L (number of spins)
    computation_time: float      # wall-clock seconds
    memory_usage_mb:  float      # peak tracemalloc MB
    residual:         float      # ||L[rho]||_F
    fidelity_vs_ed:   float      # F(rho_ED, rho_method); NaN for ED itself
    trace_dist_vs_ed: float      # 1/2 Tr|rho_ED - rho|; NaN for ED
    converged:        bool
    obs_sx:           float
    obs_sz:           float
    additional_metrics: Dict = field(default_factory=dict)

# ─────────────────────────────────────────────────────────────────────────────
# OPERATORS  (Pauli matrices, kron helpers)
# ─────────────────────────────────────────────────────────────────────────────

I2   = np.eye(2, dtype=complex)
sx   = np.array([[0, 1],   [1,  0]],  dtype=complex)
sy   = np.array([[0, -1j], [1j, 0]],  dtype=complex)
sz   = np.array([[1, 0],   [0, -1]],  dtype=complex)
smin = np.array([[0, 0],   [1,  0]],  dtype=complex)


def kron_op(op, site, N):
    mats = [I2] * N
    mats[site] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def rotation_matrix_y(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]])


def build_hamiltonian(N, h, J):
    dim = 2 ** N
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(N):
        H += h * kron_op(sx, i, N)
    for i in range(N - 1):
        H += J * kron_op(sz, i, N) @ kron_op(sz, i + 1, N)
    return 2 * H   # factor-of-2 convention matching NetKet


def build_jump_ops(N, gamma=1.0):
    Ry     = rotation_matrix_y(-np.pi / 2)
    sm_rot = Ry @ smin @ Ry.T
    return [np.sqrt(gamma) * kron_op(sm_rot, i, N) for i in range(N)]

# ─────────────────────────────────────────────────────────────────────────────
# LINDBLAD  &  METRICS
# ─────────────────────────────────────────────────────────────────────────────

def lindblad_rhs(rho, H, jump_ops):
    drho = -1j * (H @ rho - rho @ H)
    for op in jump_ops:
        opd = op.conj().T
        LdL = opd @ op
        drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


def expect(rho, op):
    return float(np.real(np.trace(op @ rho)))


def compute_obs(rho, N):
    sx_mean = np.mean([expect(rho, kron_op(sx, i, N)) for i in range(N)])
    sz_mean = np.mean([expect(rho, kron_op(sz, i, N)) for i in range(N)])
    return float(sx_mean), float(sz_mean)


def fidelity(rho1, rho2):
    """Uhlmann fidelity F(rho1, rho2)."""
    vals, vecs = np.linalg.eigh(rho1)
    vals  = np.maximum(vals, 0)
    sqrt1 = vecs @ np.diag(np.sqrt(vals)) @ vecs.conj().T
    M     = sqrt1 @ rho2 @ sqrt1
    eigM  = np.maximum(np.linalg.eigvalsh(M), 0)
    return float(np.clip(np.real(np.sum(np.sqrt(eigM)))**2, 0, 1))


def trace_distance(rho1, rho2):
    """1/2 * Tr|rho1 - rho2|."""
    return 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(rho1 - rho2))))


def residual_norm(H, jump_ops, rho):
    return float(np.linalg.norm(lindblad_rhs(rho, H, jump_ops)))

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: EXACT DIAGONALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_ed(L, config: BenchmarkConfig) -> MethodResult:
    print(f"\n  [ED] L={L}  (dim={2**L}, Liouv.={4**L}) ...", end=" ", flush=True)

    tracemalloc.start()
    t0 = time.perf_counter()

    H   = build_hamiltonian(L, config.h, config.J)
    ops = build_jump_ops(L, config.gamma)
    dim = 2 ** L

    H_sp = scipy.sparse.csc_matrix(H)
    I_sp = scipy.sparse.eye(dim, dtype=complex, format='csc')

    Lmat = -1j * (scipy.sparse.kron(H_sp, I_sp, format='csc')
                  - scipy.sparse.kron(I_sp, H_sp.T.tocsc(), format='csc'))

    for op in ops:
        op_sp = scipy.sparse.csc_matrix(op)
        opd   = op_sp.conj().T.tocsc()
        LdL   = (opd @ op_sp).tocsc()
        Lmat  = (Lmat
                 + scipy.sparse.kron(op_sp.conj().tocsc(), op_sp, format='csc')
                 - 0.5 * scipy.sparse.kron(I_sp, LdL.T.tocsc(), format='csc')
                 - 0.5 * scipy.sparse.kron(LdL.conj().tocsc(), I_sp, format='csc'))

    LdL_op  = (Lmat.conj().T @ Lmat).tocsc()
    ew, ev  = scipy.sparse.linalg.eigsh(LdL_op, k=1, which='SM', tol=1e-12)
    rho_vec = ev[:, 0]
    rho     = rho_vec.reshape(dim, dim)
    rho    /= np.real(np.trace(rho))

    elapsed    = time.perf_counter() - t0
    _, peak    = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    memory_mb  = peak / 1024 / 1024

    res      = residual_norm(H, ops, rho)
    sx_v, sz_v = compute_obs(rho, L)

    print(f"done in {elapsed:.3f}s  ||L[rho]|| = {res:.2e}")
    return MethodResult(
        method_name='ED',
        system_size=L,
        computation_time=elapsed,
        memory_usage_mb=memory_mb,
        residual=res,
        fidelity_vs_ed=float('nan'),
        trace_dist_vs_ed=float('nan'),
        converged=True,
        obs_sx=sx_v,
        obs_sz=sz_v,
        additional_metrics={
            'smallest_eigenvalue': float(ew[0]),
            'dim': 2**L,
            'liouv_dim': 4**L,
        }
    ), rho, H, ops    # also return rho/H/ops so RK4 can compute relative metrics


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: RK4 TIME INTEGRATION
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_rk4(L, config: BenchmarkConfig, rho_ed, H, ops) -> MethodResult:
    print(f"  [RK4] L={L}  (dt={config.rk4_dt}, t_max={config.rk4_t_max}, "
          f"tol={config.rk4_tol:.0e}) ...", end=" ", flush=True)

    dim = 2 ** L

    tracemalloc.start()
    t0 = time.perf_counter()

    # Start from maximally mixed state
    rho  = np.eye(dim, dtype=complex) / dim
    dt   = config.rk4_dt
    t, step, converged = 0.0, 0, False
    res  = np.inf

    while t < config.rk4_t_max:
        k1  = lindblad_rhs(rho,             H, ops)
        k2  = lindblad_rhs(rho + 0.5*dt*k1, H, ops)
        k3  = lindblad_rhs(rho + 0.5*dt*k2, H, ops)
        k4  = lindblad_rhs(rho + dt*k3,     H, ops)
        rho = rho + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        rho /= np.real(np.trace(rho))

        res   = float(np.linalg.norm(k1))
        t    += dt
        step += 1

        if res < config.rk4_tol:
            converged = True
            break

    elapsed   = time.perf_counter() - t0
    _, peak   = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    memory_mb = peak / 1024 / 1024

    F   = fidelity(rho_ed, rho)
    TD  = trace_distance(rho_ed, rho)
    sx_v, sz_v = compute_obs(rho, L)

    status = f"converged at t={t:.1f}" if converged else f"t_max reached"
    print(f"done in {elapsed:.3f}s  ({status})  ||L[rho]|| = {res:.2e}")

    return MethodResult(
        method_name='RK4',
        system_size=L,
        computation_time=elapsed,
        memory_usage_mb=memory_mb,
        residual=res,
        fidelity_vs_ed=F,
        trace_dist_vs_ed=TD,
        converged=converged,
        obs_sx=sx_v,
        obs_sz=sz_v,
        additional_metrics={
            'final_t':   float(t),
            'n_steps':   int(step),
            'infidelity': float(1 - F),
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3: CNN  (L=8 only, loaded from .npy)
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_cnn(L, rho_ed, H, ops) -> Optional[MethodResult]:
    if L != 8:
        return None
    if not os.path.exists(CNN_RHO_FILE):
        print(f"  [CNN] {CNN_RHO_FILE} not found — skipping.")
        return None

    print(f"  [CNN] L={L}  loading {os.path.basename(CNN_RHO_FILE)} ...",
          end=" ", flush=True)

    t0  = time.perf_counter()
    rho = np.load(CNN_RHO_FILE).astype(complex)
    rho /= np.real(np.trace(rho))
    elapsed = time.perf_counter() - t0

    F   = fidelity(rho_ed, rho)
    TD  = trace_distance(rho_ed, rho)
    res = residual_norm(H, ops, rho)
    sx_v, sz_v = compute_obs(rho, L)

    print(f"done in {elapsed:.4f}s  ||L[rho]|| = {res:.2e}  F = {F:.6f}")

    return MethodResult(
        method_name='CNN',
        system_size=L,
        computation_time=elapsed,
        memory_usage_mb=0.0,    # loaded file, negligible
        residual=res,
        fidelity_vs_ed=F,
        trace_dist_vs_ed=TD,
        converged=False,        # CNN wasn't run to convergence in this script
        obs_sx=sx_v,
        obs_sz=sz_v,
        additional_metrics={
            'infidelity': float(1 - F),
            'trained_offline': True,
            'n_train_iters': 5000,
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK SUITE
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmark(config: BenchmarkConfig = None):
    if config is None:
        config = BenchmarkConfig()

    print("=" * 70)
    print("ISING ROTATED TFI — PERFORMANCE BENCHMARK")
    print("=" * 70)
    print(f"Parameters: h={config.h:.4f}, J={config.J:.4f}, γ={config.gamma}")
    print(f"System sizes L = {config.system_sizes}  "
          f"(dim = {[2**L for L in config.system_sizes]})")
    print(f"RK4: dt={config.rk4_dt}, t_max={config.rk4_t_max}, tol={config.rk4_tol:.0e}")

    ed_results  = []
    rk4_results = []
    cnn_results = []

    for L in config.system_sizes:
        print(f"\n{'='*70}")
        print(f"  L = {L}   (dim = {2**L},  Liouv. dim = {4**L})")
        print(f"{'='*70}")

        ed_res, rho_ed, H, ops = benchmark_ed(L, config)
        ed_results.append(ed_res)

        rk4_res = benchmark_rk4(L, config, rho_ed, H, ops)
        rk4_results.append(rk4_res)

        cnn_res = benchmark_cnn(L, rho_ed, H, ops)
        if cnn_res is not None:
            cnn_results.append(cnn_res)

    return {'ed': ed_results, 'rk4': rk4_results, 'cnn': cnn_results}


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(results, config):
    ed  = results['ed']
    rk4 = results['rk4']
    cnn = results['cnn']

    print(f"\n{'='*80}")
    print("  BENCHMARK SUMMARY")
    print(f"{'='*80}")

    header = f"  {'L':>3}  {'dim':>6}  {'Method':<6}  {'Time(s)':>8}  {'Mem(MB)':>8}  "
    header += f"{'||L[rho]||':>11}  {'Fidelity':>10}  {'TD':>10}  {'<sx>':>9}  {'<sz>':>9}"
    print(header)
    print("  " + "-" * 78)

    def row(r, f_str=""):
        F_str  = f"{r.fidelity_vs_ed:.6f}"  if not np.isnan(r.fidelity_vs_ed)  else "   (ref)  "
        TD_str = f"{r.trace_dist_vs_ed:.4e}" if not np.isnan(r.trace_dist_vs_ed) else "   (ref)  "
        print(f"  {r.system_size:>3}  {2**r.system_size:>6}  {r.method_name:<6}  "
              f"{r.computation_time:>8.3f}  {r.memory_usage_mb:>8.2f}  "
              f"{r.residual:>11.3e}  {F_str:>10}  {TD_str:>10}  "
              f"{r.obs_sx:>+9.5f}  {r.obs_sz:>+9.5f}")

    # Group by L
    rk4_by_L = {r.system_size: r for r in rk4}
    cnn_by_L  = {r.system_size: r for r in cnn}
    for e in ed:
        L = e.system_size
        row(e)
        if L in rk4_by_L:
            row(rk4_by_L[L])
        if L in cnn_by_L:
            row(cnn_by_L[L])
        print("  " + "-" * 78)

    print(f"\n  RK4 convergence: "
          + ", ".join([f"L={r.system_size}: {'yes' if r.converged else 'no'}"
                       for r in rk4]))


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING — 2×3 grid matching photon benchmark layout
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {'ED': '#2166ac', 'RK4': '#d6604d', 'CNN': '#4dac26'}
MARKERS = {'ED': 'o', 'RK4': 's', 'CNN': '^'}


def plot_benchmark(results, config, outdir, outfile='benchmark_results.png'):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        'Performance Benchmark: ED vs RK4 vs CNN\n'
        f'Dissipative Rotated TFI  ($h={config.h:.4f}$, $J={config.J:.4f}$, $\\gamma={config.gamma}$)',
        fontsize=14, fontweight='bold'
    )

    all_groups = [
        ('ED',  results['ed']),
        ('RK4', results['rk4']),
        ('CNN', results['cnn']),
    ]

    def _extract(group_results, attr):
        return [getattr(r, attr) for r in group_results]

    # ── (0,0): Computation time ───────────────────────────────────────────────
    ax = axes[0, 0]
    for name, group in all_groups:
        if not group:
            continue
        Ls    = _extract(group, 'system_size')
        times = _extract(group, 'computation_time')
        ax.semilogy(Ls, times, marker=MARKERS[name], lw=2, ms=8,
                    color=COLORS[name], label=name)
    ax.set_xlabel('System size $L$')
    ax.set_ylabel('Computation time (s)')
    ax.set_title('Computation Time vs $L$', fontweight='bold')
    ax.set_xticks(config.system_sizes)
    ax.set_xticklabels([f"L={L}\n(dim={2**L})" for L in config.system_sizes])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── (0,1): Memory usage ───────────────────────────────────────────────────
    ax = axes[0, 1]
    for name, group in [('ED', results['ed']), ('RK4', results['rk4'])]:
        if not group:
            continue
        Ls  = _extract(group, 'system_size')
        mem = _extract(group, 'memory_usage_mb')
        ax.semilogy(Ls, mem, marker=MARKERS[name], lw=2, ms=8,
                    color=COLORS[name], label=name)
    ax.set_xlabel('System size $L$')
    ax.set_ylabel('Peak memory (MB)')
    ax.set_title('Memory Usage vs $L$', fontweight='bold')
    ax.set_xticks(config.system_sizes)
    ax.set_xticklabels([f"L={L}\n(dim={2**L})" for L in config.system_sizes])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── (0,2): Residual ||L[rho]||_F ─────────────────────────────────────────
    ax = axes[0, 2]
    for name, group in all_groups:
        if not group:
            continue
        Ls  = _extract(group, 'system_size')
        res = _extract(group, 'residual')
        ax.semilogy(Ls, res, marker=MARKERS[name], lw=2, ms=8,
                    color=COLORS[name], label=name)
    ax.set_xlabel('System size $L$')
    ax.set_ylabel(r'$\|\mathcal{L}[\rho]\|_F$')
    ax.set_title('Residual vs $L$', fontweight='bold')
    ax.set_xticks(config.system_sizes)
    ax.set_xticklabels([f"L={L}\n(dim={2**L})" for L in config.system_sizes])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── (1,0): Scaling — time / 4^L (Liouvillian dimension) ──────────────────
    ax = axes[1, 0]
    for name, group in [('ED', results['ed']), ('RK4', results['rk4'])]:
        if not group:
            continue
        Ls     = _extract(group, 'system_size')
        times  = _extract(group, 'computation_time')
        scaled = [t / (4**L) for t, L in zip(times, Ls)]
        ax.plot(Ls, scaled, marker=MARKERS[name], lw=2, ms=8,
                color=COLORS[name], label=f"{name} / $4^L$")
    ax.set_xlabel('System size $L$')
    ax.set_ylabel('Time / $4^L$ (s)')
    ax.set_title('Scaling Analysis  (time / Liouv. dim)', fontweight='bold')
    ax.set_xticks(config.system_sizes)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── (1,1): Fidelity F(ED, method) ─────────────────────────────────────────
    ax = axes[1, 1]
    for name, group in [('RK4', results['rk4']), ('CNN', results['cnn'])]:
        if not group:
            continue
        Ls = _extract(group, 'system_size')
        Fs = _extract(group, 'fidelity_vs_ed')
        ax.plot(Ls, Fs, marker=MARKERS[name], lw=2, ms=8,
                color=COLORS[name], label=name)
    ax.axhline(1.0, color='grey', ls='--', lw=1, label='Perfect (F=1)')
    ax.set_xlabel('System size $L$')
    ax.set_ylabel('Fidelity $F$(ED, method)')
    ax.set_title('State Fidelity vs $L$', fontweight='bold')
    ax.set_xticks(config.system_sizes)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── (1,2): Summary text ───────────────────────────────────────────────────
    ax = axes[1, 2]
    ax.axis('off')

    rk4_times = _extract(results['rk4'], 'computation_time')
    ed_times  = _extract(results['ed'],  'computation_time')
    rk4_res   = _extract(results['rk4'], 'residual')
    ed_res    = _extract(results['ed'],  'residual')
    rk4_fid   = _extract(results['rk4'], 'fidelity_vs_ed')

    lines = [
        "BENCHMARK SUMMARY",
        "",
        f"System sizes L = {config.system_sizes}",
        f"h={config.h:.4f},  J={config.J:.4f},  γ={config.gamma}",
        "",
        f"{'':>3} {'dim':>6}  {'ED(s)':>7}  {'RK4(s)':>7}  {'||L||_RK4':>11}",
        "─" * 42,
    ]
    rk4_by_L = {r.system_size: r for r in results['rk4']}
    for e in results['ed']:
        L = e.system_size
        r = rk4_by_L.get(L)
        rk4_t  = f"{r.computation_time:.3f}" if r else "N/A"
        rk4_r  = f"{r.residual:.2e}" if r else "N/A"
        lines.append(f"L={L}  {2**L:>6}  {e.computation_time:>7.3f}  {rk4_t:>7}  {rk4_r:>11}")
    lines += [
        "",
        f"RK4 avg fidelity: {np.mean(rk4_fid):.6f}",
        f"RK4 avg ||L||:    {np.mean(rk4_res):.2e}",
        f"ED  avg ||L||:    {np.mean(ed_res):.2e}",
    ]
    if results['cnn']:
        c = results['cnn'][0]
        lines += [
            "",
            f"CNN (L=8, offline):  F={c.fidelity_vs_ed:.6f}",
            f"  ||L[rho]||={c.residual:.2e}",
            f"  TD={c.trace_dist_vs_ed:.2e}",
        ]

    ax.text(0.05, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=8.5, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))
    ax.set_title('Summary', fontweight='bold')

    plt.tight_layout()

    outpath = os.path.join(outdir, outfile)
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"\nBenchmark plot saved to {outpath}")
    return outpath


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def _to_jsonable(o):
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, (int, float)):
        return o
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(x) for x in o]
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if hasattr(o, '__dataclass_fields__'):
        return _to_jsonable(asdict(o))
    try:
        return float(o)
    except Exception:
        return str(o)


def save_results_json(results, config, outdir):
    out = {
        'config': _to_jsonable(asdict(config)),
        'results': {
            method: [_to_jsonable(asdict(r)) for r in group]
            for method, group in results.items()
        }
    }
    path = os.path.join(outdir, 'benchmark_results.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Results JSON saved to {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = BenchmarkConfig(
        system_sizes=[4, 6, 8],
        rk4_dt=0.05,
        rk4_t_max=150.0,
        rk4_tol=1e-8,
    )

    results = run_benchmark(config)
    print_summary(results, config)

    outdir = get_versioned_outdir("benchmark")
    print(f"\nOutput directory: {outdir}")

    plot_benchmark(results, config, outdir)
    save_results_json(results, config, outdir)

    print("\n" + "="*70)
    print("BENCHMARK COMPLETE")
    print("="*70 + "\n")
