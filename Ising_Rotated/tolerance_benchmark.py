"""
Tolerance-Based Performance Benchmark
Dissipative Rotated 1D TFI Model  (L = 8)
==========================================

For a set of target tolerances (residual ||L[rho]||_F thresholds),
measure the wall-clock time each method needs to reach that tolerance.

Methods:
  1. ED   — sparse null-vector of L†L  (one-shot, tolerance = final residual)
  2. RK4  — Lindblad time evolution, recording residual at every step
  3. MLP  — variational NAGD training, recording residual periodically

Output:
  - Residual vs wall-clock time  (convergence trajectory plot)
  - Time-to-tolerance table and bar chart
"""

import os, time, glob as globmod, json
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Optional: MLP (JAX/Flax)
try:
    import jax
    import jax.numpy as jnp
    from jax import jit
    import flax.linen as nn
    from jax.nn.initializers import normal, zeros
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

# ─────────────────────────────────────────────────────────────────────────────
# Physical parameters  (must match CNN training)
# ─────────────────────────────────────────────────────────────────────────────
L     = 8
gp    = -0.25
Vp    = -2.0
h_field = gp / 2.0     # = -0.125
J_coup  = Vp / 4.0     # = -0.5
gamma = 1.0
DIM   = 2 ** L          # 256

# MLP hyperparameters (matched to Photon_Evolution and ed_rk4_mlp_comparison.py)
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

# Target tolerances
TOLERANCES = [1e0, 5e-1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]

# ─────────────────────────────────────────────────────────────────────────────
# Versioned output
# ─────────────────────────────────────────────────────────────────────────────
def get_versioned_outdir(base_name):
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
# Operators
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
    return 2 * H   # factor-of-2 NetKet convention

def build_jump_ops(N, gam=1.0):
    Ry     = rotation_matrix_y(-np.pi / 2)
    sm_rot = Ry @ smin @ Ry.T
    return [np.sqrt(gam) * kron_op(sm_rot, i, N) for i in range(N)]

# ─────────────────────────────────────────────────────────────────────────────
# Lindblad & residual
# ─────────────────────────────────────────────────────────────────────────────
def lindblad_rhs(rho, H, jump_ops):
    drho = -1j * (H @ rho - rho @ H)
    for op in jump_ops:
        opd = op.conj().T
        LdL = opd @ op
        drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho

def residual_norm(H, jump_ops, rho):
    return float(np.linalg.norm(lindblad_rhs(rho, H, jump_ops)))

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: ED — one-shot
# ─────────────────────────────────────────────────────────────────────────────
def run_ed(N, h, J, gam=1.0):
    """Returns (rho, H, ops, wall_time, final_residual)."""
    print(f"  [ED] L={N} ...", end=" ", flush=True)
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
    _, ev = scipy.sparse.linalg.eigsh(LdL_op, k=1, which='SM', tol=1e-12)
    rho_vec = ev[:, 0]
    rho = rho_vec.reshape(dim, dim)
    rho /= np.real(np.trace(rho))

    elapsed = time.perf_counter() - t0
    res = residual_norm(H, ops, rho)
    print(f"done in {elapsed:.3f}s  ||L[rho]|| = {res:.2e}")
    return rho, H, ops, elapsed, res

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: RK4 — record (wall_time, residual) at every step
# ─────────────────────────────────────────────────────────────────────────────
def run_rk4_traced(N, h, J, gam=1.0, dt=0.05, t_max=150.0, tol=1e-9):
    """Returns (rho, wall_times, residuals, converged)."""
    print(f"  [RK4] L={N}, dt={dt}, t_max={t_max} ...", end=" ", flush=True)

    dim = 2 ** N
    H   = build_hamiltonian(N, h, J)
    ops = build_jump_ops(N, gam)
    rho = np.eye(dim, dtype=complex) / dim

    wall_times = []
    residuals  = []
    t, step, converged = 0.0, 0, False

    t0 = time.perf_counter()

    while t < t_max:
        k1  = lindblad_rhs(rho,               H, ops)
        k2  = lindblad_rhs(rho + 0.5*dt*k1,   H, ops)
        k3  = lindblad_rhs(rho + 0.5*dt*k2,   H, ops)
        k4  = lindblad_rhs(rho + dt*k3,        H, ops)
        rho = rho + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        rho /= np.real(np.trace(rho))

        res   = float(np.linalg.norm(k1))  # L[rho] at start of step
        t    += dt
        step += 1

        # Record every 10 steps to keep arrays manageable
        if step % 10 == 0:
            wall_times.append(time.perf_counter() - t0)
            residuals.append(res)

        if res < tol:
            converged = True
            wall_times.append(time.perf_counter() - t0)
            residuals.append(res)
            break

    elapsed = time.perf_counter() - t0
    status = f"converged at t={t:.1f}" if converged else f"t_max reached"
    print(f"done in {elapsed:.3f}s  ({status}, ||L[rho]|| = {res:.2e})")

    return rho, np.array(wall_times), np.array(residuals), converged

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3: MLP — record (wall_time, residual) during training
# ─────────────────────────────────────────────────────────────────────────────
def run_mlp_traced(H_np, jump_ops_np):
    """Returns (rho, wall_times, residuals)."""
    if not HAS_JAX:
        print("  [MLP] JAX not available — skipping.")
        return None, None, None

    print(f"  [MLP] Training {MLP_N_ITERS} iterations ...", end=" ", flush=True)

    H_jax     = jnp.array(H_np, dtype=complex)
    c_ops_jax = [jnp.array(op, dtype=complex) for op in jump_ops_np]

    class DensityMatrixMLP(nn.Module):
        hidden_size: int = MLP_HIDDEN
        @nn.compact
        def __call__(self, indices):
            x = indices / DIM
            x = nn.Dense(features=self.hidden_size)(x)
            x = nn.tanh(x)
            x = nn.Dense(features=self.hidden_size)(x)
            x = nn.tanh(x)
            x = nn.Dense(features=2, kernel_init=normal(1e-2), bias_init=zeros)(x)
            amplitude = jnp.exp(x[..., 0])
            phase     = x[..., 1]
            return amplitude * jnp.exp(1j * phase)

    def construct_rho(params, apply_fn):
        ns, ms      = jnp.meshgrid(jnp.arange(DIM), jnp.arange(DIM), indexing='ij')
        all_indices = jnp.stack([ns.ravel(), ms.ravel()], axis=-1).astype(jnp.float32)
        all_elements = jax.vmap(lambda idx: apply_fn(params, idx))(all_indices)
        rho = all_elements.reshape(DIM, DIM)
        rho = (rho + rho.conj().T) / 2
        rho = rho / jnp.trace(rho)
        return rho

    def lindblad_rhs_jax(rho, H_j, c_ops_j):
        drho = -1j * (H_j @ rho - rho @ H_j)
        for op in c_ops_j:
            opd = op.conj().T
            LdL = opd @ op
            drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
        return drho

    def loss_fn(params):
        rho   = construct_rho(params, apply_fn)
        L_rho = lindblad_rhs_jax(rho, H_jax, c_ops_jax)
        loss  = jnp.real(jnp.trace(L_rho.conj().T @ L_rho))
        eigenvalues = jnp.linalg.eigvalsh(rho)
        pos_penalty = MLP_POS_WEIGHT * jnp.sum(jnp.maximum(0, -eigenvalues)**2)
        return loss + pos_penalty, {'lindblad_loss': loss, 'positivity_penalty': pos_penalty}

    model  = DensityMatrixMLP(hidden_size=MLP_HIDDEN)
    rng    = jax.random.PRNGKey(0)
    params = model.init(rng, jnp.array([0.5, 0.5]))
    apply_fn = lambda p, x: model.apply(p, x)

    @jit
    def compute_loss_and_grad(params):
        return jax.value_and_grad(loss_fn, has_aux=True)(params)

    x      = params
    x_old  = params
    mean_g = jax.tree.map(lambda p: jnp.zeros_like(p), params)
    var_g  = jax.tree.map(lambda p: jnp.zeros_like(p), params)

    @jit
    def nagd_step(x, x_old, mean_g, var_g, it, lr):
        nesterov_beta = it / (it + 3.0)
        y = jax.tree.map(lambda xi, xo: xi + nesterov_beta * (xi - xo), x, x_old)
        (loss_val, info), grads = compute_loss_and_grad(y)
        grad_norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)))
        clip_scale = jnp.minimum(1.0, MLP_GRAD_CLIP / (grad_norm + 1e-8))
        grads = jax.tree.map(lambda g: g * clip_scale, grads)
        new_mean_g = jax.tree.map(lambda m, g: MLP_BETA1*m + (1-MLP_BETA1)*g, mean_g, grads)
        new_var_g  = jax.tree.map(lambda v, g, m: MLP_BETA2*v + (1-MLP_BETA2)*(g-m)**2,
                                  var_g, grads, new_mean_g)
        var_corrected = jax.tree.map(lambda v: v / (1 - MLP_BETA2**(it+1)), new_var_g)
        precond = jax.tree.map(lambda v: jnp.sqrt(v) + MLP_EPS, var_corrected)
        new_x = jax.tree.map(lambda yi, g, pc: yi - lr/pc * g, y, grads, precond)
        return new_x, y, new_mean_g, new_var_g, loss_val, info

    wall_times = []
    residuals  = []
    lr_peak    = MLP_LR_PEAK
    best_x, best_loss = x, float('inf')

    t0 = time.perf_counter()

    # Record initial residual at t=0
    rho_np = np.array(construct_rho(best_x, apply_fn))
    res = residual_norm(H_np, jump_ops_np, rho_np)
    wall_times.append(time.perf_counter() - t0)
    residuals.append(res)

    for i in range(MLP_N_ITERS):
        if i < MLP_WARMUP:
            lr = MLP_LR_MIN + (lr_peak - MLP_LR_MIN) * i / MLP_WARMUP
        else:
            progress = (i - MLP_WARMUP) / (MLP_N_ITERS - MLP_WARMUP)
            lr = MLP_LR_MIN + 0.5 * (lr_peak - MLP_LR_MIN) * (1 + np.cos(np.pi * progress))

        x_new, _, mean_g_new, var_g_new, loss_val, info = nagd_step(
            x, x_old, mean_g, var_g, float(i), lr)

        if np.isnan(float(loss_val)):
            lr_peak /= 2
            x     = best_x
            x_old = best_x
            mean_g = jax.tree.map(lambda p: jnp.zeros_like(p), x)
            var_g  = jax.tree.map(lambda p: jnp.zeros_like(p), x)
            continue

        mean_g = mean_g_new
        var_g  = var_g_new
        x_old  = x
        x      = x_new
        lv = float(loss_val)
        if lv < best_loss:
            best_x, best_loss = x, lv

        # Record residual every 50 iterations using best_x for monotonic curve
        if i % 50 == 0:
            # Compute actual residual in NumPy for consistency
            rho_np = np.array(construct_rho(best_x, apply_fn))
            res = residual_norm(H_np, jump_ops_np, rho_np)
            wall_times.append(time.perf_counter() - t0)
            residuals.append(res)

        if i % 1000 == 0:
            print(f"\n    Iter {i:5d}: loss = {loss_val:.4e}", end="", flush=True)

    # Final residual from best params
    rho_mlp = np.array(construct_rho(best_x, apply_fn))
    res_final = residual_norm(H_np, jump_ops_np, rho_mlp)
    wall_times.append(time.perf_counter() - t0)
    residuals.append(res_final)

    elapsed = time.perf_counter() - t0
    print(f"\n  [MLP] Done in {elapsed:.1f}s  ||L[rho]|| = {res_final:.2e}")

    return rho_mlp, np.array(wall_times), np.array(residuals)

# ─────────────────────────────────────────────────────────────────────────────
# Time-to-tolerance extraction
# ─────────────────────────────────────────────────────────────────────────────
def time_to_tolerance(wall_times, residuals, tolerances):
    """For each tolerance, return the wall-clock time when residual first drops below it.
    Returns NaN if the tolerance was never reached."""
    results = {}
    for tol in tolerances:
        idx = np.where(residuals <= tol)[0]
        if len(idx) > 0:
            results[tol] = wall_times[idx[0]]
        else:
            results[tol] = float('nan')
    return results

# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {'ED': '#2166ac', 'RK4': '#d6604d', 'MLP': '#e6ab02'}

def plot_tolerance_benchmark(ed_time, ed_res, rk4_times, rk4_res,
                              mlp_times, mlp_res, tolerances, outdir):
    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30)

    # ── Panel A: Residual vs wall-clock time ──────────────────────────────────
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(rk4_times, rk4_res, color=COLORS['RK4'], lw=2, label='RK4')
    if mlp_times is not None:
        ax.semilogy(mlp_times, mlp_res, color=COLORS['MLP'], lw=2, label='MLP')
    # ED: single point
    ax.plot(ed_time, ed_res, 'o', color=COLORS['ED'], ms=12, zorder=5,
            label=f'ED ({ed_time:.2f}s)')

    # Horizontal lines at target tolerances
    for tol in tolerances:
        ax.axhline(tol, color='grey', ls=':', lw=0.7, alpha=0.5)
        ax.text(ax.get_xlim()[0] + 0.01, tol * 1.3, f'{tol:.0e}',
                fontsize=7, color='grey', alpha=0.7)

    ax.set_xlabel('Wall-clock time (s)', fontsize=12)
    ax.set_ylabel(r'Residual $\|\mathcal{L}[\rho]\|_F$', fontsize=12)
    ax.set_title('A. Convergence: Residual vs Wall-Clock Time', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # ── Panel B: Time-to-tolerance bar chart ──────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])

    rk4_ttt = time_to_tolerance(rk4_times, rk4_res, tolerances)
    mlp_ttt = time_to_tolerance(mlp_times, mlp_res, tolerances) if mlp_times is not None else {}

    # Only show tolerances where at least one method reached
    show_tols = [t for t in tolerances
                 if not np.isnan(rk4_ttt.get(t, float('nan')))
                 or not np.isnan(mlp_ttt.get(t, float('nan')))]

    if show_tols:
        x_pos = np.arange(len(show_tols))
        width = 0.35

        rk4_vals = [rk4_ttt.get(t, float('nan')) for t in show_tols]
        ax.bar(x_pos - width/2, rk4_vals, width, color=COLORS['RK4'], label='RK4', alpha=0.85)

        if mlp_ttt:
            mlp_vals = [mlp_ttt.get(t, float('nan')) for t in show_tols]
            ax.bar(x_pos + width/2, mlp_vals, width, color=COLORS['MLP'], label='MLP', alpha=0.85)

        # ED line (fixed time, all tolerances it beats)
        ed_reached = [t for t in show_tols if ed_res <= t]
        if ed_reached:
            ax.axhline(ed_time, color=COLORS['ED'], ls='--', lw=2, label=f'ED = {ed_time:.2f}s')

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f'{t:.0e}' for t in show_tols], fontsize=8, rotation=30)
        ax.set_xlabel('Target tolerance', fontsize=11)
        ax.set_ylabel('Time to reach (s)', fontsize=11)
        ax.set_title('B. Time to Reach Tolerance', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, axis='y', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No tolerances reached', ha='center', va='center',
                transform=ax.transAxes, fontsize=12)

    # ── Panel C: Summary table ────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    ax.axis('off')

    lines = [
        "TIME-TO-TOLERANCE  SUMMARY",
        f"System:  Rotated TFI,  L={L},  h={h_field:.4f},  J={J_coup:.4f}",
        "",
        f"{'Tolerance':<12} {'ED':>10} {'RK4':>10}",
    ]
    if mlp_ttt:
        lines[-1] += f" {'MLP':>10}"
    lines.append("─" * (35 if not mlp_ttt else 46))

    for tol in tolerances:
        ed_str  = f"{ed_time:.3f}s" if ed_res <= tol else "  ✗"
        rk4_str = f"{rk4_ttt[tol]:.3f}s" if not np.isnan(rk4_ttt[tol]) else "  ✗"
        line = f"{tol:<12.0e} {ed_str:>10} {rk4_str:>10}"
        if mlp_ttt:
            mlp_str = f"{mlp_ttt[tol]:.3f}s" if not np.isnan(mlp_ttt.get(tol, float('nan'))) else "  ✗"
            line += f" {mlp_str:>10}"
        lines.append(line)

    lines += [
        "",
        f"ED  final residual: {ed_res:.2e}",
        f"RK4 final residual: {rk4_res[-1]:.2e}",
    ]
    if mlp_res is not None:
        lines.append(f"MLP final residual: {mlp_res[-1]:.2e}")

    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=8.5, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))
    ax.set_title('C. Summary', fontsize=13, fontweight='bold')

    fig.suptitle(
        'Tolerance-Based Benchmark — Dissipative Rotated TFI Model\n'
        f'$L = {L}$,  $h = {h_field:.4f}$,  $J = {J_coup:.4f}$,  $\\gamma = {gamma}$',
        fontsize=14, fontweight='bold', y=1.02,
    )

    outpath = os.path.join(outdir, 'tolerance_benchmark.png')
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {outpath}")
    return outpath

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("TOLERANCE-BASED BENCHMARK — Dissipative Rotated TFI")
    print(f"L={L}, h={h_field}, J={J_coup}, gamma={gamma}")
    print(f"Target tolerances: {TOLERANCES}")
    print("=" * 70)

    # 1. ED
    print("\n1. Exact Diagonalization")
    rho_ed, H_ed, ops_ed, t_ed, res_ed = run_ed(L, h_field, J_coup, gamma)

    # 2. RK4
    print("\n2. RK4 Time Integration")
    rho_rk4, rk4_wt, rk4_res, rk4_conv = run_rk4_traced(
        L, h_field, J_coup, gamma, dt=0.05, t_max=150.0, tol=1e-9)

    # 3. MLP
    print("\n3. MLP Variational Training")
    rho_mlp, mlp_wt, mlp_res = run_mlp_traced(H_ed, ops_ed)

    # 4. Time-to-tolerance tables
    print(f"\n{'='*70}")
    print("TIME-TO-TOLERANCE RESULTS")
    print(f"{'='*70}")

    rk4_ttt = time_to_tolerance(rk4_wt, rk4_res, TOLERANCES)
    mlp_ttt = time_to_tolerance(mlp_wt, mlp_res, TOLERANCES) if mlp_wt is not None else {}

    header = f"{'Tolerance':<12} {'ED':>12} {'RK4':>12}"
    if mlp_ttt:
        header += f" {'MLP':>12}"
    print(header)
    print("-" * len(header))

    for tol in TOLERANCES:
        ed_str  = f"{t_ed:.4f}s" if res_ed <= tol else "  ✗"
        rk4_str = f"{rk4_ttt[tol]:.4f}s" if not np.isnan(rk4_ttt[tol]) else "  ✗"
        line = f"{tol:<12.0e} {ed_str:>12} {rk4_str:>12}"
        if mlp_ttt:
            mlp_str = f"{mlp_ttt[tol]:.4f}s" if not np.isnan(mlp_ttt.get(tol, float('nan'))) else "  ✗"
            line += f" {mlp_str:>12}"
        print(line)

    # 5. Plot
    outdir = get_versioned_outdir("tolerance")
    print(f"\nOutput directory: {outdir}")
    plot_tolerance_benchmark(t_ed, res_ed, rk4_wt, rk4_res, mlp_wt, mlp_res, TOLERANCES, outdir)

    # 6. Save JSON
    json_out = {
        'system': {'L': L, 'h': h_field, 'J': J_coup, 'gamma': gamma},
        'tolerances': TOLERANCES,
        'ed': {'time': t_ed, 'residual': res_ed},
        'rk4': {
            'time_to_tolerance': {str(k): v for k, v in rk4_ttt.items()},
            'final_residual': float(rk4_res[-1]),
            'total_time': float(rk4_wt[-1]),
            'converged': rk4_conv,
        },
    }
    if mlp_ttt:
        json_out['mlp'] = {
            'time_to_tolerance': {str(k): (v if not np.isnan(v) else None) for k, v in mlp_ttt.items()},
            'final_residual': float(mlp_res[-1]),
            'total_time': float(mlp_wt[-1]),
        }
    json_path = os.path.join(outdir, 'tolerance_results.json')
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"Results saved to {json_path}")
    print("=" * 70)
