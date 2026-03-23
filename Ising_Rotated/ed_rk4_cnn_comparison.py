"""
Three-Way Method Comparison: ED vs RK4 vs CNN
for the NESS of the 1D Rotated Dissipative TFI Model  (L = 8)
=============================================================

Model parameters (must match CNN training in devOpenTFIsingRotated.py):
  gp = -0.25  →  h = gp/2  = -0.125   (transverse field, x-direction)
  Vp = -2.0   →  J = Vp/4  = -0.5     (Ising ZZ coupling)
  gamma = 1.0                           (unit dissipation rate)
  L = 8                                 (spins, OBC)

CNN architecture: 2-layer Conv (6→20 features) + Dense head
CNN training: NetKet NAGD, 5000 iterations

Prerequisite — extract the CNN density matrix first:
  cd /path/to/NAGDopen-2
  python extract_cnn.py          # produces  cnn_rho_L8.npy
  cp cnn_rho_L8.npy  "<Ising Rotated>/"

Methods compared:
  1. Exact Diagonalization (ED)   — sparse null-vector of L†L  [gold standard]
  2. RK4 time integration         — matrix-free Lindblad evolution on rho
  3. CNN variational ansatz       — loaded from  cnn_rho_L8.npy

Benchmarks (matching photon-system layout):
  - Observables : <sx>, <sy>, <sz>, <szsz>
  - Fidelity    : F(rho_method, rho_ED)
  - Infidelity  : 1 - F
  - Trace dist. : 1/2 Tr|rho1 - rho2|
  - Residual    : ||L[rho]||_F
  - Wall-clock time for ED and RK4; CNN is offline-trained
"""

import os, sys, time, glob as globmod
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────────────────────────────────
# Physical parameters   (must match CNN training exactly)
# ─────────────────────────────────────────────────────────────────────────────
L     = 8
gp    = -0.25
Vp    = -2.0
h     = gp / 2.0    # = -0.125
J     = Vp / 4.0    # = -0.5
gamma = 1.0

# Path to CNN density matrix (produced by extract_cnn.py)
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
# Pauli matrices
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


# ─────────────────────────────────────────────────────────────────────────────
# Model builders  (matching NetKet / ed_rk4_comparison.py conventions exactly)
# ─────────────────────────────────────────────────────────────────────────────
def rotation_matrix_y(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]])


def build_hamiltonian(N, h, J):
    """
    H = h * sum_i sx_i + J * sum_i sz_i sz_{i+1}  (OBC)
    Multiplied by 2 to match NetKet's LocalLiouvillian(2*ha, ...) convention.
    """
    dim = 2 ** N
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(N):
        H += h * kron_op(sx, i, N)
    for i in range(N - 1):
        H += J * kron_op(sz, i, N) @ kron_op(sz, i + 1, N)
    return 2 * H


def build_jump_ops(N, gamma=1.0):
    """
    Rotated sigma_minus:  L_i = sqrt(gamma) * R_y(-pi/2) sigma^- R_y(-pi/2)^T
    """
    Ry     = rotation_matrix_y(-np.pi / 2)
    sm_rot = Ry @ smin @ Ry.T
    return [np.sqrt(gamma) * kron_op(sm_rot, i, N) for i in range(N)]


# ─────────────────────────────────────────────────────────────────────────────
# Lindblad RHS — matrix-free, operates on rho (dim x dim) directly
# ─────────────────────────────────────────────────────────────────────────────
def lindblad_rhs(rho, H, jump_ops):
    """L[rho] = -i[H, rho] + sum_k (L_k rho L_k† - 1/2 {L_k†L_k, rho})"""
    drho = -1j * (H @ rho - rho @ H)
    for op in jump_ops:
        opd = op.conj().T
        LdL = opd @ op
        drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


# ─────────────────────────────────────────────────────────────────────────────
# Observables & metrics
# ─────────────────────────────────────────────────────────────────────────────
def expect(rho, op):
    return np.real(np.trace(op @ rho))


def compute_obs(rho, N):
    MX = np.mean([expect(rho, kron_op(sx, i, N)) for i in range(N)])
    MY = np.mean([expect(rho, kron_op(sy, i, N)) for i in range(N)])
    MZ = np.mean([expect(rho, kron_op(sz, i, N)) for i in range(N)])
    ZZ = np.mean([expect(rho, kron_op(sz, i, N) @ kron_op(sz, i + 1, N))
                  for i in range(N - 1)])
    return dict(sx=MX, sy=MY, sz=MZ, szsz=ZZ)


def fidelity(rho1, rho2):
    """Uhlmann fidelity F(rho1, rho2) = (Tr sqrt(sqrt(rho1) rho2 sqrt(rho1)))^2"""
    vals, vecs = np.linalg.eigh(rho1)
    vals = np.maximum(vals, 0)
    sqrt1 = vecs @ np.diag(np.sqrt(vals)) @ vecs.conj().T
    M = sqrt1 @ rho2 @ sqrt1
    eigM = np.maximum(np.linalg.eigvalsh(M), 0)
    return float(np.clip(np.real(np.sum(np.sqrt(eigM))) ** 2, 0, 1))


def trace_distance(rho1, rho2):
    """1/2 * Tr|rho1 - rho2|  (half sum of absolute eigenvalues of difference)"""
    eigvals = np.linalg.eigvalsh(rho1 - rho2)
    return 0.5 * float(np.sum(np.abs(eigvals)))


def residual_norm(H, jump_ops, rho):
    """||L[rho]||_F  (how far rho is from true NESS)"""
    return float(np.linalg.norm(lindblad_rhs(rho, H, jump_ops)))


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: Exact Diagonalization — sparse Liouvillian, eigsh on L†L
# ─────────────────────────────────────────────────────────────────────────────
def solve_exact(N, h, J, gamma=1.0, verbose=True):
    """
    Find NESS as null vector of L†L using the sparse eigensolver.
    Liouvillian is built as a sparse matrix directly (no dense intermediate),
    making this feasible for L=8 (Liouv. dim = 4^8 = 65536).
    """
    if verbose:
        print(f"  [ED] N={N} (dim={2**N}, Liouv.={4**N}) ...", end=" ", flush=True)
    t0 = time.perf_counter()

    dim = 2 ** N
    H   = build_hamiltonian(N, h, J)
    ops = build_jump_ops(N, gamma)

    # Build Liouvillian as sparse matrix using kron products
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

    LdL_op = (Lmat.conj().T @ Lmat).tocsc()
    ew, ev = scipy.sparse.linalg.eigsh(LdL_op, k=1, which='SM', tol=1e-12)

    rho_vec = ev[:, 0]
    rho = rho_vec.reshape(dim, dim)
    rho /= np.real(np.trace(rho))

    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"done in {elapsed:.3f}s  (smallest eigenvalue = {ew[0]:.2e})")
    return rho, H, ops, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: RK4 time integration — matrix-free Lindblad on rho (dim x dim)
# ─────────────────────────────────────────────────────────────────────────────
def solve_rk4(N, h, J, gamma=1.0, dt=0.05, t_max=150.0, tol=1e-8, verbose=True):
    """
    Evolve the Lindblad master equation using 4th-order Runge-Kutta.
    Matrix-free: applies L[rho] directly on the dim x dim density matrix,
    avoiding the 4^N x 4^N superoperator (essential for N=8).
    Stops when ||L[rho]||_F < tol.
    """
    if verbose:
        print(f"  [RK4] N={N} (dt={dt}, t_max={t_max}, tol={tol:.0e}) ...",
              end=" ", flush=True)
    t0 = time.perf_counter()

    dim = 2 ** N
    H   = build_hamiltonian(N, h, J)
    ops = build_jump_ops(N, gamma)

    # Start from maximally mixed state (neutral, unbiased initial condition)
    rho = np.eye(dim, dtype=complex) / dim

    history = dict(t=[], res_norm=[], sx=[], sz=[], purity=[])
    t, step, converged = 0.0, 0, False
    res = np.inf

    while t < t_max:
        k1 = lindblad_rhs(rho,               H, ops)
        k2 = lindblad_rhs(rho + 0.5*dt*k1,   H, ops)
        k3 = lindblad_rhs(rho + 0.5*dt*k2,   H, ops)
        k4 = lindblad_rhs(rho + dt*k3,        H, ops)
        rho = rho + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        rho /= np.real(np.trace(rho))  # renormalise to correct floating-point drift

        res   = float(np.linalg.norm(k1))   # ||L[rho]|| at start of step (reuse k1)
        t    += dt
        step += 1

        if step % 200 == 0:
            obs = compute_obs(rho, N)
            history['t'].append(t)
            history['res_norm'].append(res)
            history['sx'].append(obs['sx'])
            history['sz'].append(obs['sz'])
            history['purity'].append(float(np.real(np.trace(rho @ rho))))

        if res < tol:
            converged = True
            break

    elapsed = time.perf_counter() - t0
    status  = f"converged at t={t:.1f}" if converged else f"t_max={t_max} reached"
    if verbose:
        print(f"done in {elapsed:.3f}s  ({status}, ||L[rho]|| = {res:.2e})")

    for k in history:
        history[k] = np.array(history[k])
    return rho, H, ops, elapsed, history, converged


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3: CNN — load pre-extracted density matrix from .npy file
# ─────────────────────────────────────────────────────────────────────────────
def load_cnn(path, verbose=True):
    """
    Load the CNN NESS density matrix saved by extract_cnn.py.
    The CNN was trained with NetKet NAGD (5000 iterations) on the same
    L=8 rotated dissipative TFI model.
    """
    if not os.path.exists(path):
        print(f"\n[CNN] File not found: {path}")
        print("      Run  extract_cnn.py  in the NAGDopen-2 directory first,")
        print("      then copy  cnn_rho_L8.npy  into this directory.")
        print("      Command:")
        print("        cd /path/to/NAGDopen-2")
        print("        python extract_cnn.py")
        print(f"        cp cnn_rho_L8.npy \"{os.path.dirname(path)}/\"")
        sys.exit(1)

    t0  = time.perf_counter()
    rho = np.load(path).astype(complex)
    rho /= np.real(np.trace(rho))
    elapsed = time.perf_counter() - t0

    if verbose:
        purity = float(np.real(np.trace(rho @ rho)))
        print(f"  [CNN] Loaded  {os.path.basename(path)}"
              f"  shape={rho.shape}  Tr[rho^2]={purity:.6f}")
    return rho, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# Print summary table
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(N, results):
    obs_ed, obs_rk4, obs_cnn = results['obs_ed'], results['obs_rk4'], results['obs_cnn']
    print(f"\n{'='*76}")
    print(f"  THREE-WAY SUMMARY  —  L={N},  h={h:.4f},  J={J:.4f},  gamma={gamma}")
    print(f"{'='*76}")
    print(f"  {'Observable':<10} {'ED':>12} {'RK4':>12} {'CNN':>12}"
          f"  {'|ED-RK4|':>10} {'|ED-CNN|':>10}")
    print(f"  {'-'*70}")
    for key, lab in [('sx', '<sx>'), ('sy', '<sy>'), ('sz', '<sz>'), ('szsz', '<szsz>')]:
        ve, vr, vc = obs_ed[key], obs_rk4[key], obs_cnn[key]
        print(f"  {lab:<10} {ve:>12.8f} {vr:>12.8f} {vc:>12.8f}"
              f"  {abs(ve-vr):>10.2e} {abs(ve-vc):>10.2e}")

    print(f"\n  {'Metric':<28} {'RK4':>12} {'CNN':>12}")
    print(f"  {'-'*54}")
    for label, val_r, val_c in [
        ('Fidelity F(ED, .)',     results['F_rk4'],       results['F_cnn']),
        ('Infidelity 1-F',        1-results['F_rk4'],     1-results['F_cnn']),
        ('Trace distance',        results['TD_rk4'],      results['TD_cnn']),
        ('Residual ||L[rho]||',   results['res_rk4'],     results['res_cnn']),
    ]:
        print(f"  {label:<28} {val_r:>12.4e} {val_c:>12.4e}")

    print(f"\n  Wall-clock: "
          f"ED = {results['t_ed']:.3f}s  |  "
          f"RK4 = {results['t_rk4']:.3f}s  |  "
          f"CNN load = {results['t_cnn']:.3f}s  (trained offline with NetKet NAGD)")
    print(f"  RK4 converged: {results['converged']}")


# ─────────────────────────────────────────────────────────────────────────────
# Plotting — 3x3 grid matching the photon-system comparison layout
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {'ed': '#2166ac', 'rk4': '#d6604d', 'cnn': '#4dac26'}


def plot_three_way(N, results, outdir, outfile='three_way_comparison.png'):
    fig = plt.figure(figsize=(16, 13))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

    hist    = results['history']
    obs_ed  = results['obs_ed']
    obs_rk4 = results['obs_rk4']
    obs_cnn = results['obs_cnn']
    rho_ed  = results['rho_ed']
    rho_rk4 = results['rho_rk4']
    rho_cnn = results['rho_cnn']

    # ── A: RK4 residual convergence ──────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(hist['t'], hist['res_norm'], color=COLORS['rk4'], lw=1.8)
    ax.axhline(results['res_cnn'], color=COLORS['cnn'], lw=1.5, ls='--',
               label=f"CNN  ||L[rho]|| = {results['res_cnn']:.1e}")
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\|\mathcal{L}[\rho]\|_F$')
    ax.set_title('A. RK4 Residual Convergence', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── B: Observable convergence ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(hist['t'], hist['sx'], color=COLORS['rk4'], lw=1.8,
            label=r'RK4 $\langle\sigma_x\rangle$')
    ax.plot(hist['t'], hist['sz'], color=COLORS['rk4'], lw=1.8, ls='--',
            label=r'RK4 $\langle\sigma_z\rangle$')
    ax.axhline(obs_ed['sx'],  color=COLORS['ed'],  lw=1.5, ls='-',
               label=r'ED $\langle\sigma_x\rangle$')
    ax.axhline(obs_ed['sz'],  color=COLORS['ed'],  lw=1.5, ls='--',
               label=r'ED $\langle\sigma_z\rangle$')
    ax.axhline(obs_cnn['sx'], color=COLORS['cnn'], lw=1.5, ls='-.',
               label=r'CNN $\langle\sigma_x\rangle$')
    ax.axhline(obs_cnn['sz'], color=COLORS['cnn'], lw=1.5, ls=':',
               label=r'CNN $\langle\sigma_z\rangle$')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Magnetisation')
    ax.set_title('B. Magnetisation vs Time', fontweight='bold')
    ax.legend(fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)

    # ── C: Purity convergence ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(hist['t'], hist['purity'], color=COLORS['rk4'], lw=1.8, label='RK4')
    purity_ed  = float(np.real(np.trace(rho_ed  @ rho_ed)))
    purity_cnn = float(np.real(np.trace(rho_cnn @ rho_cnn)))
    ax.axhline(purity_ed,  color=COLORS['ed'],  lw=1.5, ls='--', label='ED')
    ax.axhline(purity_cnn, color=COLORS['cnn'], lw=1.5, ls=':',  label='CNN')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\mathrm{Tr}[\rho^2]$')
    ax.set_title('C. Purity', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── D, E, F: Density matrices (real part) ─────────────────────────────────
    vmax = max(float(np.abs(np.real(rho_ed)).max()), 0.05)
    vmin = -0.3 * vmax
    for col, rho, label in [
        (0, rho_ed,  'D. ED  $\\rho$ (real)'),
        (1, rho_rk4, 'E. RK4 $\\rho$ (real)'),
        (2, rho_cnn, 'F. CNN $\\rho$ (real)'),
    ]:
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(np.real(rho), cmap='RdBu_r', vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f'{label},  L={N}', fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')

    # ── G: |ED - RK4| error matrix ────────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    diff_rk4 = np.abs(rho_ed - rho_rk4)
    dmax = max(float(diff_rk4.max()), 1e-10)
    im = ax.imshow(diff_rk4, cmap='hot_r',
                   norm=matplotlib.colors.LogNorm(vmin=1e-10, vmax=dmax))
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(r'G. $|\rho_{ED} - \rho_{RK4}|$', fontweight='bold')
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')

    # ── H: |ED - CNN| error matrix ────────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 1])
    diff_cnn = np.abs(rho_ed - rho_cnn)
    dmax = max(float(diff_cnn.max()), 1e-6)
    im = ax.imshow(diff_cnn, cmap='hot_r',
                   norm=matplotlib.colors.LogNorm(vmin=1e-8, vmax=dmax))
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(r'H. $|\rho_{ED} - \rho_{CNN}|$', fontweight='bold')
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')

    # ── I: Performance metrics summary ────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    ax.axis('off')
    lines = [
        "PERFORMANCE  METRICS",
        "",
        f"System:  L={N},  h={h:.4f},  J={J:.4f},  γ={gamma}",
        f"dim = {2**N}   (Liouv. dim = {4**N})",
        "",
        f"{'Metric':<18}{'RK4':>10}{'CNN':>10}",
        "─" * 40,
        f"{'Fidelity F':<18}{results['F_rk4']:>10.6f}{results['F_cnn']:>10.6f}",
        f"{'Infidelity 1-F':<18}{1-results['F_rk4']:>10.2e}{1-results['F_cnn']:>10.2e}",
        f"{'Trace dist.':<18}{results['TD_rk4']:>10.2e}{results['TD_cnn']:>10.2e}",
        f"{'||L[rho]||':<18}{results['res_rk4']:>10.2e}{results['res_cnn']:>10.2e}",
        "",
        f"{'Timing':<18}{'ED':>8}{'RK4':>8}",
        "─" * 36,
        f"{'Wall-clock (s)':<18}{results['t_ed']:>8.2f}{results['t_rk4']:>8.2f}",
        f"CNN: trained offline (NetKet NAGD)",
        "",
        f"<sx>  ED={obs_ed['sx']:+.5f}  RK4={obs_rk4['sx']:+.5f}  CNN={obs_cnn['sx']:+.5f}",
        f"<sz>  ED={obs_ed['sz']:+.5f}  RK4={obs_rk4['sz']:+.5f}  CNN={obs_cnn['sz']:+.5f}",
        f"<szsz> ED={obs_ed['szsz']:+.5f}  RK4={obs_rk4['szsz']:+.5f}  CNN={obs_cnn['szsz']:+.5f}",
    ]
    ax.text(0.04, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=7.5, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))
    ax.set_title('I. Summary', fontweight='bold')

    fig.suptitle(
        'ED vs RK4 vs CNN — Dissipative Rotated TFI Model\n'
        f'$h = g_p/2 = {h:.4f}$,  $J = V_p/4 = {J:.4f}$,  '
        f'$\\gamma = {gamma}$,  $L = {N}$  (OBC)',
        fontsize=13, fontweight='bold', y=1.01,
    )

    outpath = os.path.join(outdir, outfile)
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to {outpath}")
    return outpath


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Dissipative Rotated TFI — Three-Way Comparison: ED / RK4 / CNN")
    print(f"Parameters: gp={gp}, Vp={Vp} → h={h}, J={J}, gamma={gamma}, L={L}")
    print(f"Hilbert space dim = {2**L}   (Liouvillian dim = {4**L})\n")

    # ── 1. Load CNN density matrix ────────────────────────────────────────────
    print(f"Loading CNN rho from  {CNN_RHO_FILE} ...")
    rho_cnn, t_cnn = load_cnn(CNN_RHO_FILE)

    # ── 2. Exact Diagonalization ──────────────────────────────────────────────
    print("\nRunning Exact Diagonalization ...")
    rho_ed, H_ed, ops_ed, t_ed = solve_exact(L, h, J, gamma)

    # ── 3. RK4 time integration ───────────────────────────────────────────────
    print("\nRunning RK4 ...")
    rho_rk4, H_rk4, ops_rk4, t_rk4, history, converged = solve_rk4(
        L, h, J, gamma, dt=0.05, t_max=150.0, tol=1e-8
    )

    # ── 4. Observables ────────────────────────────────────────────────────────
    obs_ed  = compute_obs(rho_ed,  L)
    obs_rk4 = compute_obs(rho_rk4, L)
    obs_cnn = compute_obs(rho_cnn, L)

    # ── 5. Metrics ────────────────────────────────────────────────────────────
    F_rk4   = fidelity(rho_ed, rho_rk4)
    F_cnn   = fidelity(rho_ed, rho_cnn)
    TD_rk4  = trace_distance(rho_ed, rho_rk4)
    TD_cnn  = trace_distance(rho_ed, rho_cnn)
    res_ed  = residual_norm(H_ed, ops_ed, rho_ed)
    res_rk4 = residual_norm(H_rk4, ops_rk4, rho_rk4)
    res_cnn = residual_norm(H_ed,  ops_ed,  rho_cnn)

    results = dict(
        rho_ed=rho_ed, rho_rk4=rho_rk4, rho_cnn=rho_cnn,
        obs_ed=obs_ed, obs_rk4=obs_rk4, obs_cnn=obs_cnn,
        F_rk4=F_rk4, F_cnn=F_cnn,
        TD_rk4=TD_rk4, TD_cnn=TD_cnn,
        res_ed=res_ed, res_rk4=res_rk4, res_cnn=res_cnn,
        t_ed=t_ed, t_rk4=t_rk4, t_cnn=t_cnn,
        history=history, converged=converged,
    )

    # ── 6. Summary ────────────────────────────────────────────────────────────
    print_summary(L, results)

    # ── 7. Versioned output directory ──────────────────────────────────────────
    outdir = get_versioned_outdir("comparison")
    print(f"\nOutput directory: {outdir}")

    # ── 8. Plot ───────────────────────────────────────────────────────────────
    plot_three_way(L, results, outdir, 'three_way_comparison.png')
