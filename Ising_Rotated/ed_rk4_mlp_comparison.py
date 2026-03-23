"""
Four-Way Method Comparison: ED vs RK4 vs MLP vs CNN
for the NESS of the 1D Rotated Dissipative TFI Model  (L = 8)
===============================================================

Model parameters (must match CNN training in devOpenTFIsingRotated.py):
  gp = -0.25  ->  h = gp/2  = -0.125   (transverse field, x-direction)
  Vp = -2.0   ->  J = Vp/4  = -0.5     (Ising ZZ coupling)
  gamma = 1.0                           (unit dissipation rate)
  L = 8                                 (spins, OBC)

Methods compared:
  1. Exact Diagonalization (ED)   -- sparse null-vector of L+L  [gold standard]
  2. RK4 time integration         -- matrix-free Lindblad evolution on rho
  3. MLP variational ansatz       -- trained inline with NAGD optimizer
  4. CNN variational ansatz       -- loaded from cnn_rho_L8.npy (NetKet NAGD)

MLP/CNN training parameters are matched to Photon_Evolution/cnn_rk4_comparison.py:
  iterations=5000, lr_peak=3e-3, lr_min=1e-5, hidden_size=128,
  NAGD + AdaBelief (beta1=0.9, beta2=0.999, eps=1e-9),
  grad_clip=1.0, warmup=500 steps, positivity_penalty=10.0
"""

import os, sys, time, json, glob as globmod
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import jax
import jax.numpy as jnp
from jax import jit
import flax.linen as nn
from jax.nn.initializers import normal, zeros

# ---------------------------------------------------------------------------
# Physical parameters   (must match CNN training exactly)
# ---------------------------------------------------------------------------
L     = 8
gp    = -0.25
Vp    = -2.0
h_field = gp / 2.0    # = -0.125   (renamed to avoid clash with Python builtin)
J_coup  = Vp / 4.0    # = -0.5
gamma = 1.0

DIM = 2 ** L  # Hilbert space dimension = 256

# MLP training parameters (matched to Photon Evolution)
MLP_N_ITERS    = 5000
MLP_LR_PEAK    = 3e-3
MLP_LR_MIN     = 1e-5
MLP_HIDDEN     = 128
MLP_WARMUP     = 500
MLP_BETA1      = 0.9
MLP_BETA2      = 0.999
MLP_EPS        = 1e-9
MLP_GRAD_CLIP  = 1.0
MLP_POS_WEIGHT = 10.0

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


# ---------------------------------------------------------------------------
# Pauli matrices
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------
def rotation_matrix_y(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]])


def build_hamiltonian(N, h, J):
    """H = h * sum_i sx_i + J * sum_i sz_i sz_{i+1}  (OBC), times 2 for NetKet convention."""
    dim = 2 ** N
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(N):
        H += h * kron_op(sx, i, N)
    for i in range(N - 1):
        H += J * kron_op(sz, i, N) @ kron_op(sz, i + 1, N)
    return 2 * H


def build_jump_ops(N, gam=1.0):
    """Rotated sigma_minus: L_i = sqrt(gamma) * R_y(-pi/2) sigma^- R_y(-pi/2)^T"""
    Ry     = rotation_matrix_y(-np.pi / 2)
    sm_rot = Ry @ smin @ Ry.T
    return [np.sqrt(gam) * kron_op(sm_rot, i, N) for i in range(N)]


# ---------------------------------------------------------------------------
# Lindblad RHS (NumPy — for RK4 and residual)
# ---------------------------------------------------------------------------
def lindblad_rhs(rho, H, jump_ops):
    drho = -1j * (H @ rho - rho @ H)
    for op in jump_ops:
        opd = op.conj().T
        LdL = opd @ op
        drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


# ---------------------------------------------------------------------------
# Lindblad RHS (JAX — for MLP training)
# ---------------------------------------------------------------------------
def lindblad_rhs_jax(rho, H_jax, c_ops_jax):
    drho = -1j * (H_jax @ rho - rho @ H_jax)
    for op in c_ops_jax:
        opd = op.conj().T
        LdL = opd @ op
        drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


# ---------------------------------------------------------------------------
# Observables & metrics
# ---------------------------------------------------------------------------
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
    vals, vecs = np.linalg.eigh(rho1)
    vals = np.maximum(vals, 0)
    sqrt1 = vecs @ np.diag(np.sqrt(vals)) @ vecs.conj().T
    M = sqrt1 @ rho2 @ sqrt1
    eigM = np.maximum(np.linalg.eigvalsh(M), 0)
    return float(np.clip(np.real(np.sum(np.sqrt(eigM))) ** 2, 0, 1))


def trace_distance(rho1, rho2):
    eigvals = np.linalg.eigvalsh(rho1 - rho2)
    return 0.5 * float(np.sum(np.abs(eigvals)))


def residual_norm(H, jump_ops, rho):
    return float(np.linalg.norm(lindblad_rhs(rho, H, jump_ops)))


# ---------------------------------------------------------------------------
# METHOD 1: Exact Diagonalization
# ---------------------------------------------------------------------------
def solve_exact(N, h, J, gam=1.0, verbose=True):
    if verbose:
        print(f"  [ED] N={N} (dim={2**N}, Liouv.={4**N}) ...", end=" ", flush=True)
    t0 = time.perf_counter()

    dim = 2 ** N
    H   = build_hamiltonian(N, h, J)
    ops = build_jump_ops(N, gam)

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


# ---------------------------------------------------------------------------
# METHOD 2: RK4 time integration
# ---------------------------------------------------------------------------
def solve_rk4(N, h, J, gam=1.0, dt=0.05, t_max=150.0, tol=1e-8, verbose=True):
    if verbose:
        print(f"  [RK4] N={N} (dt={dt}, t_max={t_max}, tol={tol:.0e}) ...",
              end=" ", flush=True)
    t0 = time.perf_counter()

    dim = 2 ** N
    H   = build_hamiltonian(N, h, J)
    ops = build_jump_ops(N, gam)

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
        rho /= np.real(np.trace(rho))

        res   = float(np.linalg.norm(k1))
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


# ---------------------------------------------------------------------------
# METHOD 3: MLP — train inline to minimise ||L[rho]||^2
# ---------------------------------------------------------------------------

class DensityMatrixMLP(nn.Module):
    """MLP that maps (i, j) index pair -> complex amplitude rho[i,j].
    Architecture and hyperparameters match Photon_Evolution exactly."""
    hidden_size: int = MLP_HIDDEN

    @nn.compact
    def __call__(self, indices):
        x = indices / DIM                                    # normalise to [0, 1]
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.tanh(x)
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.tanh(x)
        x = nn.Dense(features=2, kernel_init=normal(1e-2), bias_init=zeros)(x)
        amplitude = jnp.exp(x[..., 0])
        phase     = x[..., 1]
        return amplitude * jnp.exp(1j * phase)


def construct_density_matrix_from_mlp(params, apply_fn):
    """Build full DIM x DIM density matrix from the MLP (vectorised)."""
    ns, ms      = jnp.meshgrid(jnp.arange(DIM), jnp.arange(DIM), indexing='ij')
    all_indices = jnp.stack([ns.ravel(), ms.ravel()], axis=-1).astype(jnp.float32)
    all_elements = jax.vmap(lambda idx: apply_fn(params, idx))(all_indices)
    rho = all_elements.reshape(DIM, DIM)
    rho = (rho + rho.conj().T) / 2     # enforce Hermiticity
    rho = rho / jnp.trace(rho)         # enforce unit trace
    return rho


def steady_state_loss(params, model_apply, H_jax, c_ops_jax):
    """||L[rho]||^2 + positivity penalty.  Returns (total, aux_dict)."""
    rho   = construct_density_matrix_from_mlp(params, model_apply)
    L_rho = lindblad_rhs_jax(rho, H_jax, c_ops_jax)
    loss  = jnp.real(jnp.trace(L_rho.conj().T @ L_rho))

    eigenvalues        = jnp.linalg.eigvalsh(rho)
    positivity_penalty = MLP_POS_WEIGHT * jnp.sum(jnp.maximum(0, -eigenvalues)**2)

    return loss + positivity_penalty, {
        'lindblad_loss':      loss,
        'positivity_penalty': positivity_penalty,
    }


def train_mlp_steady_state(H_np, jump_ops_np, verbose=True):
    """
    Train MLP to minimise ||L[rho]||^2 using NAGD-style optimisation.
    All hyperparameters match Photon_Evolution/cnn_rk4_comparison.py exactly.
    """
    if verbose:
        print(f"  [MLP] Training {MLP_N_ITERS} iterations "
              f"(lr_peak={MLP_LR_PEAK}, hidden={MLP_HIDDEN}, NAGD) ...")

    H_jax    = jnp.array(H_np, dtype=complex)
    c_ops_jax = [jnp.array(op, dtype=complex) for op in jump_ops_np]

    model  = DensityMatrixMLP(hidden_size=MLP_HIDDEN)
    rng    = jax.random.PRNGKey(0)
    params = model.init(rng, jnp.array([0.5, 0.5]))

    apply_fn = lambda p, x: model.apply(p, x)

    @jit
    def loss_fn(params):
        return steady_state_loss(params, apply_fn, H_jax, c_ops_jax)

    @jit
    def compute_loss_and_grad(params):
        return jax.value_and_grad(loss_fn, has_aux=True)(params)

    # NAGD state
    x      = params
    x_old  = params
    beta1, beta2, eps = MLP_BETA1, MLP_BETA2, MLP_EPS
    max_grad_norm = MLP_GRAD_CLIP
    mean_g = jax.tree.map(lambda p: jnp.zeros_like(p), params)
    var_g  = jax.tree.map(lambda p: jnp.zeros_like(p), params)

    @jit
    def nagd_step(x, x_old, mean_g, var_g, it, lr):
        nesterov_beta = it / (it + 3.0)
        y = jax.tree.map(lambda xi, xo: xi + nesterov_beta * (xi - xo), x, x_old)

        (loss_val, info), grads = compute_loss_and_grad(y)

        grad_norm = jnp.sqrt(sum(
            jnp.sum(g**2) for g in jax.tree.leaves(grads)))
        clip_scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1e-8))
        grads = jax.tree.map(lambda g: g * clip_scale, grads)

        new_mean_g = jax.tree.map(
            lambda m, g: beta1 * m + (1 - beta1) * g, mean_g, grads)
        new_var_g = jax.tree.map(
            lambda v, g, m: beta2 * v + (1 - beta2) * (g - m) ** 2,
            var_g, grads, new_mean_g)

        var_corrected = jax.tree.map(
            lambda v: v / (1 - beta2 ** (it + 1)), new_var_g)
        precond = jax.tree.map(
            lambda v: jnp.sqrt(v) + eps, var_corrected)

        new_x = jax.tree.map(
            lambda yi, g, pc: yi - lr / pc * g, y, grads, precond)

        return new_x, y, new_mean_g, new_var_g, loss_val, info

    losses   = []
    t0       = time.perf_counter()
    lr_peak  = MLP_LR_PEAK
    lr_min   = MLP_LR_MIN
    warmup   = MLP_WARMUP

    best_x, best_loss = x, float('inf')

    for i in range(MLP_N_ITERS):
        if i < warmup:
            lr = lr_min + (lr_peak - lr_min) * i / warmup
        else:
            progress = (i - warmup) / (MLP_N_ITERS - warmup)
            lr = lr_min + 0.5 * (lr_peak - lr_min) * (1 + np.cos(np.pi * progress))

        x_new, _, mean_g_new, var_g_new, loss_val, info = nagd_step(
            x, x_old, mean_g, var_g, float(i), lr)

        if np.isnan(float(loss_val)):
            if verbose:
                print(f"    Iter {i:5d}: NaN detected -- rolling back, "
                      f"lr_peak {lr_peak:.2e} -> {lr_peak/2:.2e}")
            lr_peak /= 2
            x     = best_x
            x_old = best_x
            mean_g = jax.tree.map(lambda p: jnp.zeros_like(p), x)
            var_g  = jax.tree.map(lambda p: jnp.zeros_like(p), x)
            losses.append(losses[-1] if losses else 0.0)
            continue

        mean_g = mean_g_new
        var_g  = var_g_new
        x_old  = x
        x      = x_new

        lv = float(loss_val)
        losses.append(lv)
        if lv < best_loss:
            best_x, best_loss = x, lv

        if i % 500 == 0 and verbose:
            print(f"    Iter {i:5d}: loss = {loss_val:.4e}  "
                  f"L[rho] = {info['lindblad_loss']:.4e}  "
                  f"pos = {info['positivity_penalty']:.4e}  "
                  f"lr = {lr:.2e}")

    elapsed = time.perf_counter() - t0
    rho_mlp = np.array(construct_density_matrix_from_mlp(best_x, apply_fn))

    if verbose:
        res = float(np.linalg.norm(lindblad_rhs(rho_mlp, H_np, jump_ops_np)))
        print(f"  [MLP] Done in {elapsed:.3f}s  ||L[rho]||_F = {res:.2e}")

    return rho_mlp, losses, elapsed


# ---------------------------------------------------------------------------
# METHOD 4: CNN — load pre-extracted density matrix
# ---------------------------------------------------------------------------
def load_cnn(path, verbose=True):
    if not os.path.exists(path):
        if verbose:
            print(f"  [CNN] File not found: {path} -- skipping.")
        return None, 0.0

    t0  = time.perf_counter()
    rho = np.load(path).astype(complex)
    rho /= np.real(np.trace(rho))
    elapsed = time.perf_counter() - t0

    if verbose:
        purity = float(np.real(np.trace(rho @ rho)))
        print(f"  [CNN] Loaded  {os.path.basename(path)}"
              f"  shape={rho.shape}  Tr[rho^2]={purity:.6f}")
    return rho, elapsed


# ---------------------------------------------------------------------------
# Print summary table
# ---------------------------------------------------------------------------
def print_summary(N, results):
    obs_ed  = results['obs_ed']
    obs_rk4 = results['obs_rk4']
    obs_mlp = results['obs_mlp']

    has_cnn = results.get('obs_cnn') is not None
    obs_cnn = results.get('obs_cnn', {})

    print(f"\n{'='*90}")
    print(f"  FOUR-WAY SUMMARY  --  L={N},  h={h_field:.4f},  J={J_coup:.4f},  gamma={gamma}")
    print(f"{'='*90}")

    if has_cnn:
        print(f"  {'Observable':<10} {'ED':>12} {'RK4':>12} {'MLP':>12} {'CNN':>12}"
              f"  {'|ED-RK4|':>10} {'|ED-MLP|':>10} {'|ED-CNN|':>10}")
        print(f"  {'-'*94}")
        for key, lab in [('sx', '<sx>'), ('sy', '<sy>'), ('sz', '<sz>'), ('szsz', '<szsz>')]:
            ve, vr, vm, vc = obs_ed[key], obs_rk4[key], obs_mlp[key], obs_cnn[key]
            print(f"  {lab:<10} {ve:>12.8f} {vr:>12.8f} {vm:>12.8f} {vc:>12.8f}"
                  f"  {abs(ve-vr):>10.2e} {abs(ve-vm):>10.2e} {abs(ve-vc):>10.2e}")
    else:
        print(f"  {'Observable':<10} {'ED':>12} {'RK4':>12} {'MLP':>12}"
              f"  {'|ED-RK4|':>10} {'|ED-MLP|':>10}")
        print(f"  {'-'*70}")
        for key, lab in [('sx', '<sx>'), ('sy', '<sy>'), ('sz', '<sz>'), ('szsz', '<szsz>')]:
            ve, vr, vm = obs_ed[key], obs_rk4[key], obs_mlp[key]
            print(f"  {lab:<10} {ve:>12.8f} {vr:>12.8f} {vm:>12.8f}"
                  f"  {abs(ve-vr):>10.2e} {abs(ve-vm):>10.2e}")

    print(f"\n  {'Metric':<28} {'RK4':>12} {'MLP':>12}", end="")
    if has_cnn:
        print(f" {'CNN':>12}")
    else:
        print()
    print(f"  {'-'*66}")

    metrics = [
        ('Fidelity F(ED, .)',   results['F_rk4'],       results['F_mlp']),
        ('Infidelity 1-F',      1-results['F_rk4'],     1-results['F_mlp']),
        ('Trace distance',      results['TD_rk4'],      results['TD_mlp']),
        ('Residual ||L[rho]||', results['res_rk4'],     results['res_mlp']),
    ]
    cnn_metrics = [
        results.get('F_cnn'),
        1 - results['F_cnn'] if results.get('F_cnn') is not None else None,
        results.get('TD_cnn'),
        results.get('res_cnn'),
    ]

    for (label, val_r, val_m), val_c in zip(metrics, cnn_metrics):
        line = f"  {label:<28} {val_r:>12.4e} {val_m:>12.4e}"
        if has_cnn and val_c is not None:
            line += f" {val_c:>12.4e}"
        print(line)

    print(f"\n  Wall-clock: "
          f"ED = {results['t_ed']:.3f}s  |  "
          f"RK4 = {results['t_rk4']:.3f}s  |  "
          f"MLP = {results['t_mlp']:.1f}s  ({MLP_N_ITERS} iters)", end="")
    if has_cnn:
        print(f"  |  CNN load = {results['t_cnn']:.3f}s  (trained offline)")
    else:
        print()
    print(f"  RK4 converged: {results['converged']}")


# ---------------------------------------------------------------------------
# Plotting — 3x3 grid
# ---------------------------------------------------------------------------
COLORS = {'ed': '#2166ac', 'rk4': '#d6604d', 'mlp': '#e6ab02', 'cnn': '#4dac26'}


def plot_comparison(N, results, outdir, outfile='four_way_comparison.png'):
    fig = plt.figure(figsize=(16, 13))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

    hist    = results['history']
    obs_ed  = results['obs_ed']
    obs_rk4 = results['obs_rk4']
    obs_mlp = results['obs_mlp']
    rho_ed  = results['rho_ed']
    rho_rk4 = results['rho_rk4']
    rho_mlp = results['rho_mlp']

    has_cnn = results.get('rho_cnn') is not None
    obs_cnn = results.get('obs_cnn', {})
    rho_cnn = results.get('rho_cnn')

    # -- A: RK4 residual convergence -------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(hist['t'], hist['res_norm'], color=COLORS['rk4'], lw=1.8, label='RK4')
    ax.axhline(results['res_mlp'], color=COLORS['mlp'], lw=1.5, ls='--',
               label=f"MLP  ||L[rho]|| = {results['res_mlp']:.1e}")
    if has_cnn:
        ax.axhline(results['res_cnn'], color=COLORS['cnn'], lw=1.5, ls=':',
                   label=f"CNN  ||L[rho]|| = {results['res_cnn']:.1e}")
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\|\mathcal{L}[\rho]\|_F$')
    ax.set_title('A. RK4 Residual Convergence', fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # -- B: Observable convergence ---------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(hist['t'], hist['sx'], color=COLORS['rk4'], lw=1.8,
            label=r'RK4 $\langle\sigma_x\rangle$')
    ax.plot(hist['t'], hist['sz'], color=COLORS['rk4'], lw=1.8, ls='--',
            label=r'RK4 $\langle\sigma_z\rangle$')
    ax.axhline(obs_ed['sx'],  color=COLORS['ed'],  lw=1.5, ls='-',
               label=r'ED $\langle\sigma_x\rangle$')
    ax.axhline(obs_ed['sz'],  color=COLORS['ed'],  lw=1.5, ls='--',
               label=r'ED $\langle\sigma_z\rangle$')
    ax.axhline(obs_mlp['sx'], color=COLORS['mlp'], lw=1.5, ls='-.',
               label=r'MLP $\langle\sigma_x\rangle$')
    if has_cnn:
        ax.axhline(obs_cnn['sx'], color=COLORS['cnn'], lw=1.5, ls=':',
                   label=r'CNN $\langle\sigma_x\rangle$')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Magnetisation')
    ax.set_title('B. Magnetisation vs Time', fontweight='bold')
    ax.legend(fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)

    # -- C: Purity convergence -------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(hist['t'], hist['purity'], color=COLORS['rk4'], lw=1.8, label='RK4')
    purity_ed  = float(np.real(np.trace(rho_ed  @ rho_ed)))
    purity_mlp = float(np.real(np.trace(rho_mlp @ rho_mlp)))
    ax.axhline(purity_ed,  color=COLORS['ed'],  lw=1.5, ls='--', label='ED')
    ax.axhline(purity_mlp, color=COLORS['mlp'], lw=1.5, ls='-.', label='MLP')
    if has_cnn:
        purity_cnn = float(np.real(np.trace(rho_cnn @ rho_cnn)))
        ax.axhline(purity_cnn, color=COLORS['cnn'], lw=1.5, ls=':', label='CNN')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\mathrm{Tr}[\rho^2]$')
    ax.set_title('C. Purity', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # -- D, E, F: Density matrices (real part) ---------------------------------
    vmax = max(float(np.abs(np.real(rho_ed)).max()), 0.05)
    vmin = -0.3 * vmax
    for col, rho, label in [
        (0, rho_ed,  'D. ED  $\\rho$ (real)'),
        (1, rho_rk4, 'E. RK4 $\\rho$ (real)'),
        (2, rho_mlp, 'F. MLP $\\rho$ (real)'),
    ]:
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(np.real(rho), cmap='RdBu_r', vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f'{label},  L={N}', fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')

    # -- G: |ED - RK4| --------------------------------------------------------
    ax = fig.add_subplot(gs[2, 0])
    diff_rk4 = np.abs(rho_ed - rho_rk4)
    dmax = max(float(diff_rk4.max()), 1e-10)
    im = ax.imshow(diff_rk4, cmap='hot_r',
                   norm=matplotlib.colors.LogNorm(vmin=1e-10, vmax=dmax))
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(r'G. $|\rho_{ED} - \rho_{RK4}|$', fontweight='bold')
    ax.set_xlabel('Column'); ax.set_ylabel('Row')

    # -- H: |ED - MLP| --------------------------------------------------------
    ax = fig.add_subplot(gs[2, 1])
    diff_mlp = np.abs(rho_ed - rho_mlp)
    dmax = max(float(diff_mlp.max()), 1e-6)
    im = ax.imshow(diff_mlp, cmap='hot_r',
                   norm=matplotlib.colors.LogNorm(vmin=1e-8, vmax=dmax))
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(r'H. $|\rho_{ED} - \rho_{MLP}|$', fontweight='bold')
    ax.set_xlabel('Column'); ax.set_ylabel('Row')

    # -- I: Summary text -------------------------------------------------------
    ax = fig.add_subplot(gs[2, 2])
    ax.axis('off')
    lines = [
        "PERFORMANCE  METRICS",
        "",
        f"System:  L={N},  h={h_field:.4f},  J={J_coup:.4f},  gamma={gamma}",
        f"dim = {2**N}   (Liouv. dim = {4**N})",
        "",
        f"{'Metric':<18}{'RK4':>10}{'MLP':>10}",
    ]
    if has_cnn:
        lines[-1] += f"{'CNN':>10}"
    lines.append("-" * (40 if not has_cnn else 50))

    def _row(label, v_rk4, v_mlp, v_cnn=None):
        s = f"{label:<18}{v_rk4:>10.6f}{v_mlp:>10.6f}"
        if v_cnn is not None:
            s += f"{v_cnn:>10.6f}"
        return s

    def _rowe(label, v_rk4, v_mlp, v_cnn=None):
        s = f"{label:<18}{v_rk4:>10.2e}{v_mlp:>10.2e}"
        if v_cnn is not None:
            s += f"{v_cnn:>10.2e}"
        return s

    lines.append(_row('Fidelity F', results['F_rk4'], results['F_mlp'],
                       results.get('F_cnn')))
    lines.append(_rowe('Infidelity 1-F', 1-results['F_rk4'], 1-results['F_mlp'],
                        1-results['F_cnn'] if has_cnn else None))
    lines.append(_rowe('Trace dist.', results['TD_rk4'], results['TD_mlp'],
                        results.get('TD_cnn')))
    lines.append(_rowe('||L[rho]||', results['res_rk4'], results['res_mlp'],
                        results.get('res_cnn')))
    lines += [
        "",
        f"Timing:  ED={results['t_ed']:.1f}s  RK4={results['t_rk4']:.1f}s",
        f"  MLP={results['t_mlp']:.1f}s ({MLP_N_ITERS} iters)",
    ]
    if has_cnn:
        lines.append(f"  CNN: trained offline (NetKet NAGD)")
    lines += [
        "",
        f"<sx>  ED={obs_ed['sx']:+.5f}  RK4={obs_rk4['sx']:+.5f}",
        f"      MLP={obs_mlp['sx']:+.5f}",
    ]
    if has_cnn:
        lines[-1] += f"  CNN={obs_cnn['sx']:+.5f}"

    ax.text(0.04, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=7, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))
    ax.set_title('I. Summary', fontweight='bold')

    title = 'ED vs RK4 vs MLP'
    if has_cnn:
        title += ' vs CNN'
    title += ' -- Dissipative Rotated TFI Model'
    fig.suptitle(
        f'{title}\n'
        f'$h = g_p/2 = {h_field:.4f}$,  $J = V_p/4 = {J_coup:.4f}$,  '
        f'$\\gamma = {gamma}$,  $L = {N}$  (OBC)',
        fontsize=13, fontweight='bold', y=1.01,
    )

    outpath = os.path.join(outdir, outfile)
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to {outpath}")
    return outpath


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Dissipative Rotated TFI -- Four-Way Comparison: ED / RK4 / MLP / CNN")
    print(f"Parameters: gp={gp}, Vp={Vp} -> h={h_field}, J={J_coup}, gamma={gamma}, L={L}")
    print(f"Hilbert space dim = {DIM}   (Liouvillian dim = {4**L})\n")

    # -- 1. Exact Diagonalization ----------------------------------------------
    print("Running Exact Diagonalization ...")
    rho_ed, H_ed, ops_ed, t_ed = solve_exact(L, h_field, J_coup, gamma)

    # -- 2. RK4 time integration -----------------------------------------------
    print("\nRunning RK4 ...")
    rho_rk4, H_rk4, ops_rk4, t_rk4, history, converged = solve_rk4(
        L, h_field, J_coup, gamma, dt=0.05, t_max=150.0, tol=1e-8
    )

    # -- 3. MLP training -------------------------------------------------------
    print(f"\nTraining MLP ({MLP_N_ITERS} iterations) ...")
    rho_mlp, mlp_losses, t_mlp = train_mlp_steady_state(H_ed, ops_ed)

    # -- 4. CNN (load if available) --------------------------------------------
    print(f"\nLoading CNN rho from  {CNN_RHO_FILE} ...")
    rho_cnn, t_cnn = load_cnn(CNN_RHO_FILE)

    # -- 5. Observables --------------------------------------------------------
    obs_ed  = compute_obs(rho_ed,  L)
    obs_rk4 = compute_obs(rho_rk4, L)
    obs_mlp = compute_obs(rho_mlp, L)
    obs_cnn = compute_obs(rho_cnn, L) if rho_cnn is not None else None

    # -- 6. Metrics ------------------------------------------------------------
    F_rk4   = fidelity(rho_ed, rho_rk4)
    F_mlp   = fidelity(rho_ed, rho_mlp)
    TD_rk4  = trace_distance(rho_ed, rho_rk4)
    TD_mlp  = trace_distance(rho_ed, rho_mlp)
    res_ed  = residual_norm(H_ed, ops_ed, rho_ed)
    res_rk4 = residual_norm(H_rk4, ops_rk4, rho_rk4)
    res_mlp = residual_norm(H_ed,  ops_ed,  rho_mlp)

    results = dict(
        rho_ed=rho_ed, rho_rk4=rho_rk4, rho_mlp=rho_mlp,
        obs_ed=obs_ed, obs_rk4=obs_rk4, obs_mlp=obs_mlp,
        F_rk4=F_rk4, F_mlp=F_mlp,
        TD_rk4=TD_rk4, TD_mlp=TD_mlp,
        res_ed=res_ed, res_rk4=res_rk4, res_mlp=res_mlp,
        t_ed=t_ed, t_rk4=t_rk4, t_mlp=t_mlp,
        history=history, converged=converged,
        mlp_losses=mlp_losses, n_iters=MLP_N_ITERS,
    )

    if rho_cnn is not None:
        F_cnn   = fidelity(rho_ed, rho_cnn)
        TD_cnn  = trace_distance(rho_ed, rho_cnn)
        res_cnn = residual_norm(H_ed, ops_ed, rho_cnn)
        results.update(
            rho_cnn=rho_cnn, obs_cnn=obs_cnn,
            F_cnn=F_cnn, TD_cnn=TD_cnn, res_cnn=res_cnn, t_cnn=t_cnn,
        )

    # -- 7. Summary ------------------------------------------------------------
    print_summary(L, results)

    # -- 8. Versioned output directory -----------------------------------------
    outdir = get_versioned_outdir("comparison")
    print(f"\nOutput directory: {outdir}")

    # -- 9. Plot ---------------------------------------------------------------
    plot_comparison(L, results, outdir)

    # -- 10. Save JSON ---------------------------------------------------------
    json_results = {
        'system': {
            'L': L, 'gp': gp, 'Vp': Vp,
            'h': h_field, 'J': J_coup, 'gamma': gamma,
            'dim': DIM, 'liouv_dim': 4**L,
        },
        'mlp_config': {
            'n_iters': MLP_N_ITERS, 'lr_peak': MLP_LR_PEAK,
            'lr_min': MLP_LR_MIN, 'hidden_size': MLP_HIDDEN,
            'warmup': MLP_WARMUP, 'beta1': MLP_BETA1, 'beta2': MLP_BETA2,
            'eps': MLP_EPS, 'grad_clip': MLP_GRAD_CLIP,
            'positivity_weight': MLP_POS_WEIGHT,
        },
        'obs': {
            'ed':  {k: float(v) for k, v in obs_ed.items()},
            'rk4': {k: float(v) for k, v in obs_rk4.items()},
            'mlp': {k: float(v) for k, v in obs_mlp.items()},
        },
        'metrics': {
            'F_rk4': float(F_rk4), 'F_mlp': float(F_mlp),
            'TD_rk4': float(TD_rk4), 'TD_mlp': float(TD_mlp),
            'res_ed': float(res_ed), 'res_rk4': float(res_rk4),
            'res_mlp': float(res_mlp),
        },
        'timing': {
            'ed': float(t_ed), 'rk4': float(t_rk4), 'mlp': float(t_mlp),
        },
        'converged': bool(converged),
    }
    if rho_cnn is not None:
        json_results['obs']['cnn'] = {k: float(v) for k, v in obs_cnn.items()}
        json_results['metrics'].update({
            'F_cnn': float(F_cnn), 'TD_cnn': float(TD_cnn),
            'res_cnn': float(res_cnn),
        })
        json_results['timing']['cnn_load'] = float(t_cnn)

    json_path = os.path.join(outdir, 'four_way_results.json')
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"Results saved to {json_path}")
    print("=" * 70 + "\n")
