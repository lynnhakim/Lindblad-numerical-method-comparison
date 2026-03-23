"""
Three-Way Method Comparison: Exact vs RK4 vs CNN
for the NESS of the Damped Photon Cavity
=========================================================

System: damped cavity without drive
  H = omega_c * a†a
  L = sqrt(gamma) * a   (single decay channel)
  NESS = |0><0|  (vacuum state, analytically exact)

Methods compared:
  1. Exact  — analytical vacuum state |0><0|  [gold standard]
  2. RK4    — matrix-free Lindblad time evolution until convergence
  3. CNN    — variational MLP trained to minimise ||L[rho]||²

Benchmarks (matching Ising-system layout):
  - Observables : <n>, <x>, <p>
  - Fidelity    : F(rho_exact, rho_method)
  - Infidelity  : 1 - F
  - Trace dist. : 1/2 Tr|rho1 - rho2|
  - Residual    : ||L[rho]||_F
  - Wall-clock time
"""

import os, time, math, json, glob as globmod
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import jax
import jax.numpy as jnp
from jax import jit
import flax.linen as nn
from jax.nn.initializers import normal, zeros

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
# SYSTEM PARAMETERS
# ============================================================================

N = 60        # Fock space cutoff
omega_c = 0.9
gamma   = 0.3
alpha   = 3    # initial coherent state amplitude

CNN_N_ITERS = 5000  # CNN training iterations

# ============================================================================
# OPERATORS
# ============================================================================

def destroy(N):
    return np.diag(np.sqrt(np.arange(1, N)), 1)

a    = destroy(N)
ad   = a.conj().T
n_op = ad @ a
x_op = (a + ad) / np.sqrt(2)          # position quadrature
p_op = 1j * (ad - a) / np.sqrt(2)     # momentum quadrature
H    = omega_c * n_op
c    = np.sqrt(gamma) * a

# ============================================================================
# LINDBLAD EQUATION
# ============================================================================

def lindblad_rhs(rho, H, c_ops):
    """Lindblad RHS — NumPy, used for RK4 and residual computation."""
    drho = -1j * (H @ rho - rho @ H)
    for op in c_ops:
        opd = op.conj().T
        LdL = opd @ op
        drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


def lindblad_rhs_jax(rho, H_jax, c_jax):
    """Lindblad RHS — JAX, used during CNN training."""
    drho = -1j * (H_jax @ rho - rho @ H_jax)
    opd  = c_jax.conj().T
    LdL  = opd @ c_jax
    drho += c_jax @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho


def coherent_dm(N, alpha):
    vec  = np.array([alpha**m / math.sqrt(math.factorial(m)) for m in range(N)],
                    dtype=complex)
    vec *= np.exp(-0.5 * abs(alpha)**2)
    return np.outer(vec, vec.conj())

# ============================================================================
# OBSERVABLES & METRICS
# ============================================================================

def expect(rho, op):
    return np.real(np.trace(op @ rho))


def compute_obs(rho):
    return dict(
        n=expect(rho, n_op),
        x=expect(rho, x_op),
        p=expect(rho, p_op),
    )


def fidelity(rho1, rho2):
    """Uhlmann fidelity F(rho1, rho2) = (Tr sqrt(sqrt(rho1) rho2 sqrt(rho1)))^2"""
    vals, vecs = np.linalg.eigh(rho1)
    vals  = np.maximum(vals, 0)
    sqrt1 = vecs @ np.diag(np.sqrt(vals)) @ vecs.conj().T
    M     = sqrt1 @ rho2 @ sqrt1
    eigM  = np.maximum(np.linalg.eigvalsh(M), 0)
    return float(np.clip(np.real(np.sum(np.sqrt(eigM)))**2, 0, 1))


def trace_distance(rho1, rho2):
    """1/2 * Tr|rho1 - rho2|  (half sum of |eigenvalues| of difference)"""
    eigvals = np.linalg.eigvalsh(rho1 - rho2)
    return 0.5 * float(np.sum(np.abs(eigvals)))


def residual_norm(rho):
    """||L[rho]||_F  (Frobenius norm of Lindbladian applied to rho)"""
    return float(np.linalg.norm(lindblad_rhs(rho, H, [c])))

# ============================================================================
# METHOD 1: EXACT — analytical vacuum state
# ============================================================================

def solve_exact(verbose=True):
    """
    The NESS of a damped cavity (H = omega_c*n, L = sqrt(gamma)*a, no drive)
    is analytically the vacuum state |0><0|.
    """
    if verbose:
        print("  [Exact] Analytical NESS = vacuum |0><0|", end=" ", flush=True)
    t0  = time.perf_counter()
    rho = np.zeros((N, N), dtype=complex)
    rho[0, 0] = 1.0
    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"  ||L[rho]||_F = {residual_norm(rho):.2e}")
    return rho, elapsed

# ============================================================================
# METHOD 2: RK4 — matrix-free Lindblad time evolution
# ============================================================================

def solve_rk4(dt=0.05, t_max=80.0, tol=1e-8, verbose=True):
    """
    Evolve Lindblad master equation with RK4 until ||L[rho]||_F < tol.
    Starts from coherent state |alpha><alpha|.
    Records residual, <n>, and purity history.
    """
    if verbose:
        print(f"  [RK4] dt={dt}, t_max={t_max}, tol={tol:.0e} ...",
              end=" ", flush=True)
    t0 = time.perf_counter()

    rho = coherent_dm(N, alpha)

    history = dict(t=[], res_norm=[], n=[], purity=[])
    t, step, converged = 0.0, 0, False
    res = np.inf

    while t < t_max:
        k1  = lindblad_rhs(rho,             H, [c])
        k2  = lindblad_rhs(rho + 0.5*dt*k1, H, [c])
        k3  = lindblad_rhs(rho + 0.5*dt*k2, H, [c])
        k4  = lindblad_rhs(rho + dt*k3,     H, [c])
        rho = rho + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        rho /= np.real(np.trace(rho))   # correct floating-point drift

        res    = float(np.linalg.norm(k1))   # reuse k1 as L[rho] at start of step
        t     += dt
        step  += 1

        if step % 50 == 0:
            obs = compute_obs(rho)
            history['t'].append(t)
            history['res_norm'].append(res)
            history['n'].append(obs['n'])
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
    return rho, elapsed, history, converged

# ============================================================================
# CNN ANSATZ FOR DENSITY MATRIX
# ============================================================================

class SimpleDensityMatrixNN(nn.Module):
    """MLP that maps (n, m) → complex amplitude rho[n,m]."""
    hidden_size: int = 128

    @nn.compact
    def __call__(self, indices):
        x = indices / N                                 # normalise to [0, 1]
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.tanh(x)
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.tanh(x)
        x = nn.Dense(features=2, kernel_init=normal(1e-2), bias_init=zeros)(x)
        amplitude = jnp.exp(x[..., 0])                 # positive amplitude
        phase     = x[..., 1]
        return amplitude * jnp.exp(1j * phase)


def construct_density_matrix_from_nn(params, apply_fn):
    """Build full N×N density matrix from the neural network (vectorised)."""
    ns, ms      = jnp.meshgrid(jnp.arange(N), jnp.arange(N), indexing='ij')
    all_indices = jnp.stack([ns.ravel(), ms.ravel()], axis=-1).astype(jnp.float32)
    all_elements = jax.vmap(lambda idx: apply_fn(params, idx))(all_indices)
    rho = all_elements.reshape(N, N)
    rho = (rho + rho.conj().T) / 2          # enforce Hermiticity
    rho = rho / jnp.trace(rho)              # enforce unit trace
    return rho


def steady_state_loss(params, model_apply, H_jax, c_jax):
    """||L[rho]||² + positivity penalty.  Returns (total, aux_dict)."""
    rho   = construct_density_matrix_from_nn(params, model_apply)
    L_rho = lindblad_rhs_jax(rho, H_jax, c_jax)
    loss  = jnp.real(jnp.trace(L_rho.conj().T @ L_rho))

    eigenvalues        = jnp.linalg.eigvalsh(rho)
    positivity_penalty = 10.0 * jnp.sum(jnp.maximum(0, -eigenvalues)**2)

    return loss + positivity_penalty, {
        'lindblad_loss':      loss,
        'positivity_penalty': positivity_penalty,
    }

# ============================================================================
# METHOD 3: CNN — train MLP to minimise ||L[rho]||²
# ============================================================================

def train_cnn_steady_state(n_iterations=CNN_N_ITERS, learning_rate=3e-3, verbose=True):
    """
    Train MLP to minimise ||L[rho]||² using NAGD-style optimisation:
      - Nesterov momentum (beta = iter/(iter+3))
      - AdaBelief adaptive preconditioning
      - Gradient clipping to prevent NaN from exp() in amplitude
      - Cosine-annealed learning rate with linear warmup
    Inspired by NAGDopen (Mellak 2022).
    """
    if verbose:
        print(f"  [CNN] Training {n_iterations} iterations (lr_peak={learning_rate}, NAGD) ...")

    H_jax = jnp.array(H, dtype=complex)
    c_jax = jnp.array(c, dtype=complex)

    model  = SimpleDensityMatrixNN(hidden_size=128)
    rng    = jax.random.PRNGKey(0)
    params = model.init(rng, jnp.array([0.5, 0.5]))

    apply_fn = lambda p, x: model.apply(p, x)

    @jit
    def loss_fn(params):
        return steady_state_loss(params, apply_fn, H_jax, c_jax)

    @jit
    def compute_loss_and_grad(params):
        return jax.value_and_grad(loss_fn, has_aux=True)(params)

    # NAGD state: Nesterov momentum + AdaBelief
    x      = params                                                    # current params
    x_old  = params                                                    # previous params
    beta1, beta2, eps = 0.9, 0.999, 1e-9
    max_grad_norm = 1.0                                                # gradient clipping
    mean_g = jax.tree.map(lambda p: jnp.zeros_like(p), params)        # 1st moment
    var_g  = jax.tree.map(lambda p: jnp.zeros_like(p), params)        # 2nd moment

    @jit
    def nagd_step(x, x_old, mean_g, var_g, it, lr):
        # Nesterov extrapolation
        nesterov_beta = it / (it + 3.0)
        y = jax.tree.map(lambda xi, xo: xi + nesterov_beta * (xi - xo), x, x_old)

        # Gradient at extrapolated point
        (loss_val, info), grads = compute_loss_and_grad(y)

        # Global gradient clipping
        grad_norm = jnp.sqrt(sum(
            jnp.sum(g**2) for g in jax.tree.leaves(grads)))
        clip_scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1e-8))
        grads = jax.tree.map(lambda g: g * clip_scale, grads)

        # AdaBelief moments
        new_mean_g = jax.tree.map(
            lambda m, g: beta1 * m + (1 - beta1) * g, mean_g, grads)
        new_var_g = jax.tree.map(
            lambda v, g, m: beta2 * v + (1 - beta2) * (g - m) ** 2,
            var_g, grads, new_mean_g)

        # Bias correction
        var_corrected = jax.tree.map(
            lambda v: v / (1 - beta2 ** (it + 1)), new_var_g)
        precond = jax.tree.map(
            lambda v: jnp.sqrt(v) + eps, var_corrected)

        # Preconditioned update
        new_x = jax.tree.map(
            lambda yi, g, pc: yi - lr / pc * g, y, grads, precond)

        return new_x, y, new_mean_g, new_var_g, loss_val, info

    losses   = []
    t0       = time.perf_counter()
    lr_peak  = learning_rate
    lr_min   = 1e-5
    warmup   = min(500, n_iterations // 10)

    # Checkpoint for NaN recovery
    best_x, best_loss = x, float('inf')

    for i in range(n_iterations):
        # Linear warmup then cosine annealing
        if i < warmup:
            lr = lr_min + (lr_peak - lr_min) * i / warmup
        else:
            progress = (i - warmup) / (n_iterations - warmup)
            lr = lr_min + 0.5 * (lr_peak - lr_min) * (1 + np.cos(np.pi * progress))

        x_new, _, mean_g_new, var_g_new, loss_val, info = nagd_step(
            x, x_old, mean_g, var_g, float(i), lr)

        # NaN recovery: rollback to best checkpoint and halve lr_peak
        if np.isnan(float(loss_val)):
            if verbose:
                print(f"    Iter {i:5d}: NaN detected — rolling back, lr_peak {lr_peak:.2e} → {lr_peak/2:.2e}")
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
    # Use best parameters found during training
    rho_cnn = np.array(construct_density_matrix_from_nn(best_x, apply_fn))

    if verbose:
        print(f"  [CNN] Done in {elapsed:.3f}s  ||L[rho]||_F = {residual_norm(rho_cnn):.2e}")

    return rho_cnn, losses, elapsed

# ============================================================================
# SUMMARY TABLE
# ============================================================================

def print_summary(results):
    obs_e = results['obs_exact']
    obs_r = results['obs_rk4']
    obs_c = results['obs_cnn']

    print(f"\n{'='*78}")
    print(f"  THREE-WAY SUMMARY  —  N={N},  ω_c={omega_c},  γ={gamma},  α={alpha}")
    print(f"{'='*78}")
    print(f"  {'Observable':<10} {'Exact':>12} {'RK4':>12} {'CNN':>12}"
          f"  {'|Exact-RK4|':>12} {'|Exact-CNN|':>12}")
    print(f"  {'-'*74}")
    for key, lab in [('n', '<n>'), ('x', '<x>'), ('p', '<p>')]:
        ve, vr, vc = obs_e[key], obs_r[key], obs_c[key]
        print(f"  {lab:<10} {ve:>12.8f} {vr:>12.8f} {vc:>12.8f}"
              f"  {abs(ve-vr):>12.2e} {abs(ve-vc):>12.2e}")

    print(f"\n  {'Metric':<28} {'RK4':>12} {'CNN':>12}")
    print(f"  {'-'*54}")
    for label, val_r, val_c in [
        ('Fidelity F(Exact, .)',  results['F_rk4'],   results['F_cnn']),
        ('Infidelity 1-F',        1-results['F_rk4'], 1-results['F_cnn']),
        ('Trace distance',        results['TD_rk4'],  results['TD_cnn']),
        ('Residual ||L[rho]||',   results['res_rk4'], results['res_cnn']),
    ]:
        print(f"  {label:<28} {val_r:>12.4e} {val_c:>12.4e}")

    print(f"\n  Wall-clock: "
          f"Exact = {results['t_exact']:.3f}s  |  "
          f"RK4 = {results['t_rk4']:.3f}s  |  "
          f"CNN = {results['t_cnn']:.3f}s  ({results['n_iters']} iters)")
    print(f"  RK4 converged: {results['converged']}")

# ============================================================================
# PLOTTING — 3×3 grid matching the Ising-system layout
# ============================================================================

COLORS = {'exact': '#2166ac', 'rk4': '#d6604d', 'cnn': '#4dac26'}

N_SHOW = min(30, N)   # show only first N_SHOW Fock states in density-matrix panels


def plot_three_way(results, outdir, outfile='three_way_comparison.png'):
    fig = plt.figure(figsize=(16, 13))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

    hist      = results['history']
    obs_exact = results['obs_exact']
    obs_rk4   = results['obs_rk4']
    obs_cnn   = results['obs_cnn']
    rho_exact = results['rho_exact']
    rho_rk4   = results['rho_rk4']
    rho_cnn   = results['rho_cnn']

    # ── A: RK4 residual convergence ──────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(hist['t'], hist['res_norm'], color=COLORS['rk4'], lw=1.8, label='RK4')
    ax.axhline(results['res_cnn'], color=COLORS['cnn'], lw=1.5, ls='--',
               label=f"CNN  ||L[ρ]|| = {results['res_cnn']:.1e}")
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\|\mathcal{L}[\rho]\|_F$')
    ax.set_title('A. RK4 Residual Convergence', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── B: Mean photon number convergence ────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(hist['t'], hist['n'], color=COLORS['rk4'], lw=1.8,
            label=r'RK4 $\langle n\rangle$')
    ax.axhline(obs_exact['n'], color=COLORS['exact'], lw=1.5, ls='--',
               label=r'Exact $\langle n\rangle$')
    ax.axhline(obs_cnn['n'],   color=COLORS['cnn'],   lw=1.5, ls=':',
               label=r'CNN $\langle n\rangle$')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\langle \hat{n} \rangle$')
    ax.set_title(r'B. Mean Photon Number $\langle n\rangle$', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── C: Purity convergence ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(hist['t'], hist['purity'], color=COLORS['rk4'], lw=1.8, label='RK4')
    purity_exact = float(np.real(np.trace(rho_exact @ rho_exact)))
    purity_cnn   = float(np.real(np.trace(rho_cnn @ rho_cnn)))
    ax.axhline(purity_exact, color=COLORS['exact'], lw=1.5, ls='--', label='Exact')
    ax.axhline(purity_cnn,   color=COLORS['cnn'],   lw=1.5, ls=':',  label='CNN')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\mathrm{Tr}[\rho^2]$')
    ax.set_title('C. Purity', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── D, E, F: Density matrices (real part, first N_SHOW Fock states) ──────
    sub = np.s_[:N_SHOW, :N_SHOW]
    vmax = max(float(np.abs(np.real(rho_exact[sub])).max()), 0.05)
    vmin = -0.1 * vmax
    for col, rho, label in [
        (0, rho_exact, 'D. Exact $\\rho$ (real)'),
        (1, rho_rk4,   'E. RK4 $\\rho$ (real)'),
        (2, rho_cnn,   'F. CNN $\\rho$ (real)'),
    ]:
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(np.real(rho[sub]), cmap='RdBu_r', vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f'{label}\n(Fock 0–{N_SHOW-1})', fontweight='bold')
        ax.set_xlabel('$m$')
        ax.set_ylabel('$n$')

    # ── G: |Exact − RK4| error matrix (log scale) ────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    diff_rk4 = np.abs(rho_exact[sub] - rho_rk4[sub])
    dmax = max(float(diff_rk4.max()), 1e-10)
    im = ax.imshow(diff_rk4, cmap='hot_r',
                   norm=matplotlib.colors.LogNorm(vmin=1e-10, vmax=dmax))
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(r'G. $|\rho_{\rm Exact} - \rho_{\rm RK4}|$', fontweight='bold')
    ax.set_xlabel('$m$')
    ax.set_ylabel('$n$')

    # ── H: |Exact − CNN| error matrix (log scale) ────────────────────────────
    ax = fig.add_subplot(gs[2, 1])
    diff_cnn = np.abs(rho_exact[sub] - rho_cnn[sub])
    dmax = max(float(diff_cnn.max()), 1e-6)
    im = ax.imshow(diff_cnn, cmap='hot_r',
                   norm=matplotlib.colors.LogNorm(vmin=1e-8, vmax=dmax))
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(r'H. $|\rho_{\rm Exact} - \rho_{\rm CNN}|$', fontweight='bold')
    ax.set_xlabel('$m$')
    ax.set_ylabel('$n$')

    # ── I: Performance metrics summary ────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    ax.axis('off')
    lines = [
        "PERFORMANCE  METRICS",
        "",
        f"System:  N={N},  ω_c={omega_c},  γ={gamma},  α={alpha}",
        f"Fock space dim = {N}",
        "",
        f"{'Metric':<20}{'RK4':>10}{'CNN':>10}",
        "─" * 42,
        f"{'Fidelity F':<20}{results['F_rk4']:>10.6f}{results['F_cnn']:>10.6f}",
        f"{'Infidelity 1-F':<20}{1-results['F_rk4']:>10.2e}{1-results['F_cnn']:>10.2e}",
        f"{'Trace dist.':<20}{results['TD_rk4']:>10.2e}{results['TD_cnn']:>10.2e}",
        f"{'||L[rho]||':<20}{results['res_rk4']:>10.2e}{results['res_cnn']:>10.2e}",
        "",
        f"{'Timing':<20}{'Exact':>8}{'RK4':>8}",
        "─" * 38,
        f"{'Wall-clock (s)':<20}{results['t_exact']:>8.3f}{results['t_rk4']:>8.2f}",
        f"CNN: {results['t_cnn']:.1f}s  ({results['n_iters']} iters)",
        "",
        f"<n>  Ex={obs_exact['n']:+.5f}  RK4={obs_rk4['n']:+.5f}  CNN={obs_cnn['n']:+.5f}",
        f"<x>  Ex={obs_exact['x']:+.5f}  RK4={obs_rk4['x']:+.5f}  CNN={obs_cnn['x']:+.5f}",
        f"<p>  Ex={obs_exact['p']:+.5f}  RK4={obs_rk4['p']:+.5f}  CNN={obs_cnn['p']:+.5f}",
        f"RK4 converged: {results['converged']}",
    ]
    ax.text(0.04, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=7.5, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))
    ax.set_title('I. Summary', fontweight='bold')

    fig.suptitle(
        'Exact vs RK4 vs CNN — Damped Photon Cavity\n'
        f'$\\omega_c = {omega_c}$,  $\\gamma = {gamma}$,  '
        f'$\\alpha = {alpha}$,  Fock cutoff $N = {N}$',
        fontsize=13, fontweight='bold', y=1.01,
    )

    outpath = os.path.join(outdir, outfile)
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to {outpath}")
    return outpath

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("DAMPED PHOTON CAVITY — Three-Way Comparison: Exact / RK4 / CNN")
    print("="*70)
    print(f"System: N={N}, ω_c={omega_c}, γ={gamma}, α={alpha}")
    print(f"NESS: vacuum |0><0|  (analytically known)\n")

    # 1. Exact
    print("Computing exact steady state ...")
    rho_exact, t_exact = solve_exact()

    # 2. RK4
    print("\nRunning RK4 ...")
    rho_rk4, t_rk4, history, converged = solve_rk4(dt=0.05, t_max=80.0, tol=1e-8)

    # 3. CNN
    print(f"\nTraining CNN ({CNN_N_ITERS} iterations) ...")
    rho_cnn, losses, t_cnn = train_cnn_steady_state(
        n_iterations=CNN_N_ITERS)

    # 4. Observables
    obs_exact = compute_obs(rho_exact)
    obs_rk4   = compute_obs(rho_rk4)
    obs_cnn   = compute_obs(rho_cnn)

    # 5. Metrics
    F_rk4     = fidelity(rho_exact, rho_rk4)
    F_cnn     = fidelity(rho_exact, rho_cnn)
    TD_rk4    = trace_distance(rho_exact, rho_rk4)
    TD_cnn    = trace_distance(rho_exact, rho_cnn)
    res_exact = residual_norm(rho_exact)
    res_rk4   = residual_norm(rho_rk4)
    res_cnn   = residual_norm(rho_cnn)

    results = dict(
        rho_exact=rho_exact, rho_rk4=rho_rk4, rho_cnn=rho_cnn,
        obs_exact=obs_exact, obs_rk4=obs_rk4, obs_cnn=obs_cnn,
        F_rk4=F_rk4, F_cnn=F_cnn,
        TD_rk4=TD_rk4, TD_cnn=TD_cnn,
        res_exact=res_exact, res_rk4=res_rk4, res_cnn=res_cnn,
        t_exact=t_exact, t_rk4=t_rk4, t_cnn=t_cnn,
        history=history, converged=converged,
        losses=losses, n_iters=CNN_N_ITERS,
    )

    # 6. Summary table
    print_summary(results)

    # 7. Versioned output directory
    outdir = get_versioned_outdir("comparison")
    print(f"\nOutput directory: {outdir}")

    # 8. Plot
    plot_three_way(results, outdir)

    # 9. Save JSON
    json_results = {
        'system': {
            'N': int(N), 'omega_c': float(omega_c),
            'gamma': float(gamma), 'alpha': float(alpha),
        },
        'obs': {
            'exact': {k: float(v) for k, v in obs_exact.items()},
            'rk4':   {k: float(v) for k, v in obs_rk4.items()},
            'cnn':   {k: float(v) for k, v in obs_cnn.items()},
        },
        'metrics': {
            'F_rk4':     float(F_rk4),
            'F_cnn':     float(F_cnn),
            'TD_rk4':    float(TD_rk4),
            'TD_cnn':    float(TD_cnn),
            'res_exact': float(res_exact),
            'res_rk4':   float(res_rk4),
            'res_cnn':   float(res_cnn),
        },
        'timing': {
            'exact': float(t_exact),
            'rk4':   float(t_rk4),
            'cnn':   float(t_cnn),
        },
        'converged': bool(converged),
        'n_iters': int(CNN_N_ITERS),
    }

    json_path = os.path.join(outdir, 'three_way_results.json')
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"Results saved to {json_path}")
    print("="*70 + "\n")
