"""
Numerical Method Comparison: RK4 vs Exact Diagonalization
for the NESS of the 1D Rotated Dissipative TFI Model
=======================================================

Model parameters match the NetKet script exactly:
  gp = -0.25  →  h = gp/2  = -0.125   (transverse field, x-direction)
  Vp = -2.0   →  J = Vp/4  = -0.5     (Ising ZZ coupling)
  gamma = 1.0                           (unit dissipation rate)

Hamiltonian (rotated dissipation convention, OBC):
  H = (gp/2) * sum_i sx_i  +  (Vp/4) * sum_i sz_i sz_{i+1}

Jump operators (rotated sigma_minus, R_y(-pi/2) rotation):
  L_i = R_y(-pi/2) @ sigma_minus @ R_y(-pi/2).T

Methods compared:
  1. Exact Diagonalization (ED)  — null vector of L^dag L via sparse eigensolver
  2. RK4 time integration        — evolve rho until ||d rho/dt|| < tol

Metrics:
  - Observables: <sx>, <sy>, <sz>, <sz sz> nearest-neighbour
  - Infidelity:  1 - F(rho_RK4, rho_ED)
  - Residual:    ||L[rho]||_F  (how far from true NESS)
  - Wall-clock time for each method
  - Scaling with system size L = 2, 3, 4, 5, 6
"""

import time, glob as globmod
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import LogLocator
import os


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
# Pauli matrices
# ─────────────────────────────────────────────────────────────────────────────
I2   = np.eye(2, dtype=complex)
sx   = np.array([[0, 1],  [1, 0]],  dtype=complex)
sy   = np.array([[0,-1j], [1j,0]],  dtype=complex)
sz   = np.array([[1, 0],  [0,-1]],  dtype=complex)
smin = np.array([[0, 0],  [1, 0]],  dtype=complex)

def kron_op(op, site, N):
    mats = [I2]*N; mats[site] = op
    out = mats[0]
    for m in mats[1:]: out = np.kron(out, m)
    return out

# ─────────────────────────────────────────────────────────────────────────────
# Model builders  (matching NetKet script conventions exactly)
# ─────────────────────────────────────────────────────────────────────────────
def rotation_matrix_y(theta):
    c, s = np.cos(theta/2), np.sin(theta/2)
    return np.array([[c, -s], [s, c]])

def build_hamiltonian(N, h, J):
    """
    H = h * sum_i sx_i  +  J * sum_i sz_i sz_{i+1}   (OBC)
    where h = gp/2, J = Vp/4 from the NetKet script.
    Note: NetKet uses factor of 2 on ha in LocalLiouvillian(2*ha, ...).
    We therefore multiply H by 2 here to stay consistent.
    """
    dim = 2**N
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(N):
        H += h * kron_op(sx, i, N)
    for i in range(N-1):
        H += J * kron_op(sz, i, N) @ kron_op(sz, i+1, N)
    return 2 * H   # factor-of-2 convention from NetKet

def build_jump_ops(N, gamma=1.0):
    """
    Rotated sigma_minus:  L_i = sqrt(gamma) * R_y(-pi/2) sigma^- R_y(-pi/2)^T
    This is the default (rotate_hamiltonian=False) convention in the NetKet script.
    """
    Ry = rotation_matrix_y(-np.pi/2)
    sm_rot = Ry @ smin @ Ry.T
    return [np.sqrt(gamma) * kron_op(sm_rot, i, N) for i in range(N)]

def build_liouvillian_dense(H, jump_ops):
    """Full Liouvillian superoperator as a dense matrix (4^N x 4^N)."""
    dim = H.shape[0]
    L = -1j * (np.kron(H, np.eye(dim)) - np.kron(np.eye(dim), H.T))
    for op in jump_ops:
        Ld  = op.conj().T
        LdL = Ld @ op
        L += (np.kron(op.conj(), op)
              - 0.5*np.kron(np.eye(dim), LdL.T)
              - 0.5*np.kron(LdL.conj(), np.eye(dim)))
    return L

# ─────────────────────────────────────────────────────────────────────────────
# Observables
# ─────────────────────────────────────────────────────────────────────────────
def expect(rho, op):
    return np.real(np.trace(op @ rho))

def compute_obs(rho, N):
    MX = np.mean([expect(rho, kron_op(sx, i, N)) for i in range(N)])
    MY = np.mean([expect(rho, kron_op(sy, i, N)) for i in range(N)])
    MZ = np.mean([expect(rho, kron_op(sz, i, N)) for i in range(N)])
    ZZ = np.mean([expect(rho, kron_op(sz,i,N)@kron_op(sz,i+1,N)) for i in range(N-1)])
    return dict(sx=MX, sy=MY, sz=MZ, szsz=ZZ)

def fidelity(rho1, rho2):
    """Uhlmann fidelity F(rho1, rho2) = (Tr sqrt(sqrt(rho1) rho2 sqrt(rho1)))^2"""
    sqrt1 = np.linalg.matrix_power(rho1, 1)   # use eigendecomp for sqrt
    vals, vecs = np.linalg.eigh(rho1)
    vals = np.maximum(vals, 0)
    sqrt_rho1 = vecs @ np.diag(np.sqrt(vals)) @ vecs.conj().T
    M = sqrt_rho1 @ rho2 @ sqrt_rho1
    eigM = np.linalg.eigvalsh(M)
    eigM = np.maximum(eigM, 0)
    F = np.real(np.sum(np.sqrt(eigM)))**2
    return np.clip(F, 0, 1)

def residual_norm(L_mat, rho):
    return np.linalg.norm(L_mat @ rho.flatten())

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: Exact Diagonalization
# ─────────────────────────────────────────────────────────────────────────────
def solve_exact(N, h, J, gamma=1.0, verbose=True):
    """
    Find NESS as the null vector of L^dag L using sparse eigensolver.
    This is exactly what the NetKet script does for benchmarking.
    """
    if verbose: print(f"  [ED] N={N} ...", end=" ", flush=True)
    t0 = time.perf_counter()

    H    = build_hamiltonian(N, h, J)
    ops  = build_jump_ops(N, gamma)
    Lmat = scipy.sparse.csc_matrix(build_liouvillian_dense(H, ops))

    LdL  = Lmat.conj().T @ Lmat
    ew, ev = scipy.sparse.linalg.eigsh(LdL, k=1, which='SM', tol=1e-12)
    rho_vec = ev[:, 0]
    dim = 2**N
    rho = rho_vec.reshape(dim, dim)
    rho /= np.real(np.trace(rho))

    elapsed = time.perf_counter() - t0
    if verbose: print(f"done in {elapsed:.3f}s  (smallest eigenvalue={ew[0]:.2e})")
    return rho, Lmat.toarray(), elapsed

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: RK4 time integration
# ─────────────────────────────────────────────────────────────────────────────
def rk4_step(L, v, dt):
    k1 = L @ v
    k2 = L @ (v + 0.5*dt*k1)
    k3 = L @ (v + 0.5*dt*k2)
    k4 = L @ (v + dt*k3)
    return v + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def solve_rk4(N, h, J, gamma=1.0, dt=0.01, t_max=80.0, tol=1e-9, verbose=True):
    """
    Time-evolve the Lindblad master equation with RK4 until convergence.
    Returns the steady-state rho, Liouvillian, elapsed time, and history.
    """
    if verbose: print(f"  [RK4] N={N} ...", end=" ", flush=True)
    t0 = time.perf_counter()

    dim  = 2**N
    H    = build_hamiltonian(N, h, J)
    ops  = build_jump_ops(N, gamma)
    Lmat = build_liouvillian_dense(H, ops)

    # Initial state: maximally mixed (neutral starting point)
    rho_vec = (np.eye(dim, dtype=complex)/dim).flatten()

    history = dict(t=[], drho_norm=[], sx=[], sz=[], purity=[])
    t = 0.0
    step = 0
    converged = False

    while t < t_max:
        rho_new = rk4_step(Lmat, rho_vec, dt)
        drho_norm = np.linalg.norm((rho_new - rho_vec)/dt)
        rho_vec = rho_new

        # Renormalise
        rho = rho_vec.reshape(dim, dim)
        rho /= np.real(np.trace(rho))
        rho_vec = rho.flatten()

        t += dt
        step += 1

        if step % 500 == 0:
            obs = compute_obs(rho, N)
            history['t'].append(t)
            history['drho_norm'].append(drho_norm)
            history['sx'].append(obs['sx'])
            history['sz'].append(obs['sz'])
            history['purity'].append(np.real(np.trace(rho @ rho)))

        if drho_norm < tol:
            converged = True
            break

    elapsed = time.perf_counter() - t0
    status = f"converged at t={t:.2f}" if converged else f"t_max={t_max} reached"
    if verbose: print(f"done in {elapsed:.3f}s  ({status}, ||drho/dt||={drho_norm:.2e})")

    for k in history: history[k] = np.array(history[k])
    return rho, Lmat, elapsed, history, converged

# ─────────────────────────────────────────────────────────────────────────────
# Single-N comparison
# ─────────────────────────────────────────────────────────────────────────────
def compare_single(N, h, J, gamma=1.0, dt=0.01, t_max=80.0, tol=1e-9):
    print(f"\n{'='*60}")
    print(f"  Single comparison  N={N}, h={h:.4f}, J={J:.4f}, gamma={gamma}")
    print(f"{'='*60}")

    rho_ed,  Lmat, t_ed              = solve_exact(N, h, J, gamma)
    rho_rk4, _,    t_rk4, hist, conv = solve_rk4(N, h, J, gamma, dt, t_max, tol)

    obs_ed  = compute_obs(rho_ed,  N)
    obs_rk4 = compute_obs(rho_rk4, N)

    F   = fidelity(rho_ed, rho_rk4)
    res_ed  = residual_norm(Lmat, rho_ed)
    res_rk4 = residual_norm(Lmat, rho_rk4)

    print(f"\n  {'Observable':<12} {'ED':>12} {'RK4':>12} {'Abs. diff':>12}")
    print(f"  {'-'*50}")
    for key in ['sx','sy','sz','szsz']:
        v_ed  = obs_ed[key]
        v_rk4 = obs_rk4[key]
        print(f"  {f'<{key}>':<12} {v_ed:>12.8f} {v_rk4:>12.8f} {abs(v_ed-v_rk4):>12.2e}")

    print(f"\n  {'Fidelity F':<25} {F:.10f}")
    print(f"  {'Infidelity 1-F':<25} {1-F:.4e}")
    print(f"  {'||L[rho_ED]||':<25} {res_ed:.4e}")
    print(f"  {'||L[rho_RK4]||':<25} {res_rk4:.4e}")
    print(f"  {'Time ED (s)':<25} {t_ed:.4f}")
    print(f"  {'Time RK4 (s)':<25} {t_rk4:.4f}")
    print(f"  {'Speedup (ED/RK4)':<25} {t_rk4/t_ed:.2f}x slower" if t_rk4 > t_ed else
          f"  {'Speedup (RK4/ED)':<25} {t_ed/t_rk4:.2f}x slower (ED)")

    return dict(N=N, rho_ed=rho_ed, rho_rk4=rho_rk4, Lmat=Lmat,
                obs_ed=obs_ed, obs_rk4=obs_rk4,
                F=F, res_ed=res_ed, res_rk4=res_rk4,
                t_ed=t_ed, t_rk4=t_rk4, history=hist, converged=conv)

# ─────────────────────────────────────────────────────────────────────────────
# Scaling benchmark across system sizes
# ─────────────────────────────────────────────────────────────────────────────
def scaling_benchmark(sizes, h, J, gamma=1.0, dt=0.01, t_max=60.0, tol=1e-8):
    print(f"\n{'='*60}")
    print(f"  Scaling benchmark: L = {sizes}")
    print(f"{'='*60}")
    records = []
    for N in sizes:
        rho_ed,  Lmat, t_ed              = solve_exact(N, h, J, gamma)
        rho_rk4, _,    t_rk4, hist, conv = solve_rk4(N, h, J, gamma, dt, t_max, tol)
        F   = fidelity(rho_ed, rho_rk4)
        res = residual_norm(Lmat, rho_rk4)
        obs_diff = {k: abs(compute_obs(rho_ed,N)[k] - compute_obs(rho_rk4,N)[k])
                    for k in ['sx','sz','szsz']}
        records.append(dict(N=N, t_ed=t_ed, t_rk4=t_rk4,
                            infidelity=1-F, res_rk4=res,
                            liouv_dim=4**N, **obs_diff))
        print(f"  N={N}: 1-F={1-F:.2e}, ||L rho_RK4||={res:.2e}, "
              f"t_ED={t_ed:.3f}s, t_RK4={t_rk4:.3f}s")
    return records

# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {'ed': '#2166ac', 'rk4': '#d6604d'}

def plot_comparison(result, scaling_records, outdir):
    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    N     = result['N']
    hist  = result['history']
    h_val = result['obs_ed']['sx']

    # ── Panel A: RK4 convergence ───────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(hist['t'], hist['drho_norm'], color=COLORS['rk4'], lw=1.8)
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\|\dot\rho\|_F$')
    ax.set_title('A. RK4 Convergence', fontweight='bold')
    ax.grid(True, alpha=0.3)

    # ── Panel B: Observable convergence toward ED value ────────────────────
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(hist['t'], hist['sx'],  color=COLORS['rk4'], lw=1.8, label=r'RK4 $\langle\sigma_x\rangle$')
    ax.plot(hist['t'], hist['sz'],  color=COLORS['rk4'], lw=1.8, ls='--', label=r'RK4 $\langle\sigma_z\rangle$')
    ax.axhline(result['obs_ed']['sx'], color=COLORS['ed'], lw=1.5, ls='-',  label=r'ED $\langle\sigma_x\rangle$')
    ax.axhline(result['obs_ed']['sz'], color=COLORS['ed'], lw=1.5, ls='--', label=r'ED $\langle\sigma_z\rangle$')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Magnetisation')
    ax.set_title('B. Magnetisation vs Time', fontweight='bold')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # ── Panel C: Purity convergence ────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(hist['t'], hist['purity'], color=COLORS['rk4'], lw=1.8, label='RK4')
    ax.axhline(np.real(np.trace(result['rho_ed'] @ result['rho_ed'])),
               color=COLORS['ed'], lw=1.5, ls='--', label='ED')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\mathrm{Tr}[\rho^2]$')
    ax.set_title('C. Purity', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Panel D: Density matrix comparison (real part) ────────────────────
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(np.real(result['rho_ed']), cmap='RdBu_r', vmin=-0.15, vmax=0.3)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f'D. ED  $\\rho$ (real), N={N}', fontweight='bold')
    ax.set_xlabel('Column'); ax.set_ylabel('Row')

    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(np.real(result['rho_rk4']), cmap='RdBu_r', vmin=-0.15, vmax=0.3)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f'E. RK4 $\\rho$ (real), N={N}', fontweight='bold')
    ax.set_xlabel('Column'); ax.set_ylabel('Row')

    ax = fig.add_subplot(gs[1, 2])
    diff = np.abs(result['rho_ed'] - result['rho_rk4'])
    im = ax.imshow(diff, cmap='hot_r', norm=plt.matplotlib.colors.LogNorm(vmin=1e-10, vmax=max(diff.max(),1e-9)))
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(r'F. $|\rho_{ED} - \rho_{RK4}|$', fontweight='bold')
    ax.set_xlabel('Column'); ax.set_ylabel('Row')

    # ── Panel G: Scaling — wall-clock time ────────────────────────────────
    Ns    = [r['N'] for r in scaling_records]
    t_eds = [r['t_ed'] for r in scaling_records]
    t_rk4s= [r['t_rk4'] for r in scaling_records]

    ax = fig.add_subplot(gs[2, 0])
    ax.semilogy(Ns, t_eds,  'o-', color=COLORS['ed'],  lw=2, ms=7, label='Exact Diag.')
    ax.semilogy(Ns, t_rk4s, 's-', color=COLORS['rk4'], lw=2, ms=7, label='RK4')
    ax.set_xlabel('System size $L$')
    ax.set_ylabel('Wall-clock time (s)')
    ax.set_title('G. Scaling: Wall-clock Time', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xticks(Ns)

    # ── Panel H: Scaling — infidelity ─────────────────────────────────────
    infids = [r['infidelity'] for r in scaling_records]
    ax = fig.add_subplot(gs[2, 1])
    ax.semilogy(Ns, infids, 'D-', color='seagreen', lw=2, ms=7)
    ax.set_xlabel('System size $L$')
    ax.set_ylabel('Infidelity $1 - F$')
    ax.set_title('H. RK4 Infidelity vs ED', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(Ns)

    # ── Panel I: Observable errors vs L ───────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    ax.semilogy(Ns, [r['sx']   for r in scaling_records], 'o-', color='crimson',   lw=2, ms=6, label=r'$\Delta\langle\sigma_x\rangle$')
    ax.semilogy(Ns, [r['sz']   for r in scaling_records], 's-', color='steelblue', lw=2, ms=6, label=r'$\Delta\langle\sigma_z\rangle$')
    ax.semilogy(Ns, [r['szsz'] for r in scaling_records], '^-', color='purple',    lw=2, ms=6, label=r'$\Delta\langle\sigma_z\sigma_z\rangle$')
    ax.set_xlabel('System size $L$')
    ax.set_ylabel('|ED − RK4|')
    ax.set_title('I. Observable Errors vs L', fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.set_xticks(Ns)

    fig.suptitle(
        'RK4 vs Exact Diagonalization — Dissipative Rotated TFI Model\n'
        f'$h = g_p/2 = {h:.4f}$,  $J = V_p/4 = {J:.4f}$,  $\\gamma = 1.0$  (OBC)',
        fontsize=13, fontweight='bold', y=1.01
    )
    outpath = os.path.join(outdir, "method_comparison.png")
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to {outpath}")

# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────
def print_summary_table(result, scaling_records):
    print(f"\n{'='*70}")
    print(f"  SUMMARY TABLE — N={result['N']} detailed comparison")
    print(f"{'='*70}")
    print(f"  {'Method':<12} {'<sx>':<12} {'<sy>':<12} {'<sz>':<12} {'<szsz>':<12} {'||Lrho||':<12} {'Time(s)':<10}")
    print(f"  {'-'*70}")
    for name, obs, res, t in [
        ('ED',  result['obs_ed'],  result['res_ed'],  result['t_ed']),
        ('RK4', result['obs_rk4'], result['res_rk4'], result['t_rk4']),
    ]:
        print(f"  {name:<12} {obs['sx']:<12.8f} {obs['sy']:<12.8f} "
              f"{obs['sz']:<12.8f} {obs['szsz']:<12.8f} {res:<12.3e} {t:<10.4f}")

    print(f"\n  Fidelity F(ED, RK4)  = {result['F']:.10f}")
    print(f"  Infidelity 1-F       = {1-result['F']:.4e}")

    print(f"\n{'='*70}")
    print(f"  SCALING SUMMARY")
    print(f"{'='*70}")
    print(f"  {'L':<6} {'Liouv. dim':<14} {'t_ED (s)':<12} {'t_RK4 (s)':<12} {'1-F':<12} {'||L rho_RK4||'}")
    print(f"  {'-'*65}")
    for r in scaling_records:
        print(f"  {r['N']:<6} {r['liouv_dim']:<14} {r['t_ed']:<12.4f} {r['t_rk4']:<12.4f} "
              f"{r['infidelity']:<12.3e} {r['res_rk4']:.3e}")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Parameters matching NetKet script exactly
    gp    = -0.25
    Vp    = -2.0
    h     = gp / 2.0    # = -0.125
    J     = Vp / 4.0    # = -0.5
    gamma = 1.0

    print("Dissipative Rotated TFI — RK4 vs Exact Diagonalization")
    print(f"Parameters: gp={gp}, Vp={Vp} → h={h}, J={J}, gamma={gamma}")

    # ── Detailed single comparison at N=4 ─────────────────────────────────
    result = compare_single(N=4, h=h, J=J, gamma=gamma,
                            dt=0.01, t_max=100.0, tol=1e-9)

    # ── Scaling benchmark L=2..6 ──────────────────────────────────────────
    scaling = scaling_benchmark(sizes=[2, 3, 4, 5, 6], h=h, J=J, gamma=gamma,
                                dt=0.01, t_max=80.0, tol=1e-8)

    # ── Summary ───────────────────────────────────────────────────────────
    print_summary_table(result, scaling)

    # ── Plot ──────────────────────────────────────────────────────────────
    outdir = get_versioned_outdir("comparison")
    print(f"\nOutput directory: {outdir}")
    plot_comparison(result, scaling, outdir)