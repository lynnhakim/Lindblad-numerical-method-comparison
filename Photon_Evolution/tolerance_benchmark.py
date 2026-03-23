"""
Tolerance-Based Performance Benchmark
Damped Photon Cavity
==========================================

For a set of target tolerances (residual ||L[rho]||_F thresholds),
measure the wall-clock time each method needs to reach that tolerance.

Methods:
  1. Exact — analytical vacuum state |0><0|  (instantaneous)
  2. RK4   — Lindblad time evolution from coherent state
  3. CNN   — variational MLP trained to minimise ||L[rho]||^2

Output:
  - Residual vs wall-clock time  (convergence trajectory plot)
  - Time-to-tolerance table and bar chart
"""

import os, time, math, json, glob as globmod
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Optional: CNN (JAX/Flax)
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
# System parameters
# ─────────────────────────────────────────────────────────────────────────────
N       = 60       # Fock space cutoff
omega_c = 0.9
gamma   = 0.3
alpha   = 3        # initial coherent state amplitude

CNN_N_ITERS = 5000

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
def destroy(n):
    return np.diag(np.sqrt(np.arange(1, n)), 1)

a    = destroy(N)
ad   = a.conj().T
n_op = ad @ a
H    = omega_c * n_op
c_op = np.sqrt(gamma) * a

# ─────────────────────────────────────────────────────────────────────────────
# Lindblad & helpers
# ─────────────────────────────────────────────────────────────────────────────
def lindblad_rhs(rho, H, c_ops):
    drho = -1j * (H @ rho - rho @ H)
    for op in c_ops:
        opd = op.conj().T
        LdL = opd @ op
        drho += op @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
    return drho

def residual_norm(rho):
    return float(np.linalg.norm(lindblad_rhs(rho, H, [c_op])))

def coherent_dm(n, alpha):
    vec  = np.array([alpha**m / math.sqrt(math.factorial(m)) for m in range(n)],
                    dtype=complex)
    vec *= np.exp(-0.5 * abs(alpha)**2)
    return np.outer(vec, vec.conj())

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: Exact — analytical vacuum state
# ─────────────────────────────────────────────────────────────────────────────
def run_exact():
    print("  [Exact] Vacuum |0><0|", end=" ", flush=True)
    t0 = time.perf_counter()
    rho = np.zeros((N, N), dtype=complex)
    rho[0, 0] = 1.0
    elapsed = time.perf_counter() - t0
    res = residual_norm(rho)
    print(f" ||L[rho]|| = {res:.2e}")
    return rho, elapsed, res

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: RK4 — record (wall_time, residual) at every step
# ─────────────────────────────────────────────────────────────────────────────
def run_rk4_traced(dt=0.05, t_max=80.0, tol=1e-9):
    print(f"  [RK4] dt={dt}, t_max={t_max} ...", end=" ", flush=True)

    rho = coherent_dm(N, alpha)
    wall_times = []
    residuals  = []
    t, step, converged = 0.0, 0, False

    t0 = time.perf_counter()

    while t < t_max:
        k1  = lindblad_rhs(rho,             H, [c_op])
        k2  = lindblad_rhs(rho + 0.5*dt*k1, H, [c_op])
        k3  = lindblad_rhs(rho + 0.5*dt*k2, H, [c_op])
        k4  = lindblad_rhs(rho + dt*k3,     H, [c_op])
        rho = rho + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        rho /= np.real(np.trace(rho))

        res   = float(np.linalg.norm(k1))
        t    += dt
        step += 1

        # Record every 5 steps
        if step % 5 == 0:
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
# METHOD 3: CNN — record (wall_time, residual) during training
# ─────────────────────────────────────────────────────────────────────────────
def run_cnn_traced(n_iterations=CNN_N_ITERS, learning_rate=3e-3):
    if not HAS_JAX:
        print("  [CNN] JAX not available — skipping.")
        return None, None, None

    print(f"  [CNN] Training {n_iterations} iterations ...", end=" ", flush=True)

    H_jax = jnp.array(H, dtype=complex)
    c_jax = jnp.array(c_op, dtype=complex)

    class SimpleDensityMatrixNN(nn.Module):
        hidden_size: int = 128
        @nn.compact
        def __call__(self, indices):
            x = indices / N
            x = nn.Dense(features=self.hidden_size)(x)
            x = nn.tanh(x)
            x = nn.Dense(features=self.hidden_size)(x)
            x = nn.tanh(x)
            x = nn.Dense(features=2, kernel_init=normal(1e-2), bias_init=zeros)(x)
            amplitude = jnp.exp(x[..., 0])
            phase     = x[..., 1]
            return amplitude * jnp.exp(1j * phase)

    def construct_rho(params, apply_fn):
        ns, ms      = jnp.meshgrid(jnp.arange(N), jnp.arange(N), indexing='ij')
        all_indices = jnp.stack([ns.ravel(), ms.ravel()], axis=-1).astype(jnp.float32)
        all_elements = jax.vmap(lambda idx: apply_fn(params, idx))(all_indices)
        rho = all_elements.reshape(N, N)
        rho = (rho + rho.conj().T) / 2
        rho = rho / jnp.trace(rho)
        return rho

    def lindblad_rhs_jax(rho, H_j, c_j):
        drho = -1j * (H_j @ rho - rho @ H_j)
        opd = c_j.conj().T
        LdL = opd @ c_j
        drho += c_j @ rho @ opd - 0.5 * (LdL @ rho + rho @ LdL)
        return drho

    def loss_fn(params):
        rho   = construct_rho(params, apply_fn)
        L_rho = lindblad_rhs_jax(rho, H_jax, c_jax)
        loss  = jnp.real(jnp.trace(L_rho.conj().T @ L_rho))
        eigenvalues = jnp.linalg.eigvalsh(rho)
        pos_penalty = 10.0 * jnp.sum(jnp.maximum(0, -eigenvalues)**2)
        return loss + pos_penalty, {'lindblad_loss': loss, 'positivity_penalty': pos_penalty}

    model  = SimpleDensityMatrixNN(hidden_size=128)
    rng    = jax.random.PRNGKey(0)
    params = model.init(rng, jnp.array([0.5, 0.5]))
    apply_fn = lambda p, x: model.apply(p, x)

    @jit
    def compute_loss_and_grad(params):
        return jax.value_and_grad(loss_fn, has_aux=True)(params)

    x      = params
    x_old  = params
    beta1, beta2, eps = 0.9, 0.999, 1e-9
    max_grad_norm = 1.0
    mean_g = jax.tree.map(lambda p: jnp.zeros_like(p), params)
    var_g  = jax.tree.map(lambda p: jnp.zeros_like(p), params)

    @jit
    def nagd_step(x, x_old, mean_g, var_g, it, lr):
        nesterov_beta = it / (it + 3.0)
        y = jax.tree.map(lambda xi, xo: xi + nesterov_beta * (xi - xo), x, x_old)
        (loss_val, info), grads = compute_loss_and_grad(y)
        grad_norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)))
        clip_scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1e-8))
        grads = jax.tree.map(lambda g: g * clip_scale, grads)
        new_mean_g = jax.tree.map(lambda m, g: beta1*m + (1-beta1)*g, mean_g, grads)
        new_var_g  = jax.tree.map(lambda v, g, m: beta2*v + (1-beta2)*(g-m)**2,
                                  var_g, grads, new_mean_g)
        var_corrected = jax.tree.map(lambda v: v / (1 - beta2**(it+1)), new_var_g)
        precond = jax.tree.map(lambda v: jnp.sqrt(v) + eps, var_corrected)
        new_x = jax.tree.map(lambda yi, g, pc: yi - lr/pc * g, y, grads, precond)
        return new_x, y, new_mean_g, new_var_g, loss_val, info

    wall_times = []
    residuals  = []
    lr_peak    = learning_rate
    lr_min     = 1e-5
    warmup     = min(500, n_iterations // 10)
    best_x, best_loss = x, float('inf')

    t0 = time.perf_counter()

    # Record initial residual at t=0
    rho_np = np.array(construct_rho(best_x, apply_fn))
    res = residual_norm(rho_np)
    wall_times.append(time.perf_counter() - t0)
    residuals.append(res)

    for i in range(n_iterations):
        if i < warmup:
            lr = lr_min + (lr_peak - lr_min) * i / warmup
        else:
            progress = (i - warmup) / (n_iterations - warmup)
            lr = lr_min + 0.5 * (lr_peak - lr_min) * (1 + np.cos(np.pi * progress))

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
            rho_np = np.array(construct_rho(best_x, apply_fn))
            res = residual_norm(rho_np)
            wall_times.append(time.perf_counter() - t0)
            residuals.append(res)

        if i % 1000 == 0:
            print(f"\n    Iter {i:5d}: loss = {loss_val:.4e}", end="", flush=True)

    # Final residual from best params
    rho_cnn = np.array(construct_rho(best_x, apply_fn))
    res_final = residual_norm(rho_cnn)
    wall_times.append(time.perf_counter() - t0)
    residuals.append(res_final)

    elapsed = time.perf_counter() - t0
    print(f"\n  [CNN] Done in {elapsed:.1f}s  ||L[rho]|| = {res_final:.2e}")

    return rho_cnn, np.array(wall_times), np.array(residuals)

# ─────────────────────────────────────────────────────────────────────────────
# Time-to-tolerance extraction
# ─────────────────────────────────────────────────────────────────────────────
def time_to_tolerance(wall_times, residuals, tolerances):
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
COLORS = {'Exact': '#2166ac', 'RK4': '#d6604d', 'CNN': '#4dac26'}

def plot_tolerance_benchmark(exact_time, exact_res, rk4_times, rk4_res,
                              cnn_times, cnn_res, tolerances, outdir):
    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30)

    # ── Panel A: Residual vs wall-clock time ──────────────────────────────────
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(rk4_times, rk4_res, color=COLORS['RK4'], lw=2, label='RK4')
    if cnn_times is not None:
        ax.semilogy(cnn_times, cnn_res, color=COLORS['CNN'], lw=2, label='CNN')
    ax.plot(exact_time, exact_res, 'o', color=COLORS['Exact'], ms=12, zorder=5,
            label=f'Exact ({exact_time:.4f}s)')

    for tol in tolerances:
        ax.axhline(tol, color='grey', ls=':', lw=0.7, alpha=0.5)

    ax.set_xlabel('Wall-clock time (s)', fontsize=12)
    ax.set_ylabel(r'Residual $\|\mathcal{L}[\rho]\|_F$', fontsize=12)
    ax.set_title('A. Convergence: Residual vs Wall-Clock Time', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # ── Panel B: Time-to-tolerance bar chart ──────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])

    rk4_ttt = time_to_tolerance(rk4_times, rk4_res, tolerances)
    cnn_ttt = time_to_tolerance(cnn_times, cnn_res, tolerances) if cnn_times is not None else {}

    show_tols = [t for t in tolerances
                 if not np.isnan(rk4_ttt.get(t, float('nan')))
                 or not np.isnan(cnn_ttt.get(t, float('nan')))]

    if show_tols:
        x_pos = np.arange(len(show_tols))
        width = 0.35

        rk4_vals = [rk4_ttt.get(t, float('nan')) for t in show_tols]
        ax.bar(x_pos - width/2, rk4_vals, width, color=COLORS['RK4'], label='RK4', alpha=0.85)

        if cnn_ttt:
            cnn_vals = [cnn_ttt.get(t, float('nan')) for t in show_tols]
            ax.bar(x_pos + width/2, cnn_vals, width, color=COLORS['CNN'], label='CNN', alpha=0.85)

        exact_reached = [t for t in show_tols if exact_res <= t]
        if exact_reached:
            ax.axhline(exact_time, color=COLORS['Exact'], ls='--', lw=2,
                       label=f'Exact = {exact_time:.4f}s')

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f'{t:.0e}' for t in show_tols], fontsize=8, rotation=30)
        ax.set_xlabel('Target tolerance', fontsize=11)
        ax.set_ylabel('Time to reach (s)', fontsize=11)
        ax.set_title('B. Time to Reach Tolerance', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, axis='y', alpha=0.3)

    # ── Panel C: Summary table ────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    ax.axis('off')

    lines = [
        "TIME-TO-TOLERANCE  SUMMARY",
        f"System:  Photon cavity,  N={N},  omega_c={omega_c},  gamma={gamma}",
        "",
        f"{'Tolerance':<12} {'Exact':>10} {'RK4':>10}",
    ]
    if cnn_ttt:
        lines[-1] += f" {'CNN':>10}"
    lines.append("─" * (35 if not cnn_ttt else 46))

    for tol in tolerances:
        ex_str  = f"{exact_time:.4f}s" if exact_res <= tol else "  ✗"
        rk4_str = f"{rk4_ttt[tol]:.3f}s" if not np.isnan(rk4_ttt[tol]) else "  ✗"
        line = f"{tol:<12.0e} {ex_str:>10} {rk4_str:>10}"
        if cnn_ttt:
            cnn_str = f"{cnn_ttt[tol]:.3f}s" if not np.isnan(cnn_ttt.get(tol, float('nan'))) else "  ✗"
            line += f" {cnn_str:>10}"
        lines.append(line)

    lines += [
        "",
        f"Exact final residual: {exact_res:.2e}",
        f"RK4   final residual: {rk4_res[-1]:.2e}",
    ]
    if cnn_res is not None:
        lines.append(f"CNN   final residual: {cnn_res[-1]:.2e}")

    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=8.5, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))
    ax.set_title('C. Summary', fontsize=13, fontweight='bold')

    fig.suptitle(
        'Tolerance-Based Benchmark — Damped Photon Cavity\n'
        f'$N = {N}$,  $\\omega_c = {omega_c}$,  $\\gamma = {gamma}$,  $\\alpha = {alpha}$',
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
    print("\n" + "=" * 70)
    print("TOLERANCE-BASED BENCHMARK — Damped Photon Cavity")
    print(f"N={N}, omega_c={omega_c}, gamma={gamma}, alpha={alpha}")
    print(f"Target tolerances: {TOLERANCES}")
    print("=" * 70)

    # 1. Exact
    print("\n1. Exact (Analytical)")
    rho_exact, t_exact, res_exact = run_exact()

    # 2. RK4
    print("\n2. RK4 Time Integration")
    rho_rk4, rk4_wt, rk4_res, rk4_conv = run_rk4_traced(dt=0.05, t_max=80.0, tol=1e-9)

    # 3. CNN
    print("\n3. CNN Variational Training")
    rho_cnn, cnn_wt, cnn_res = run_cnn_traced(n_iterations=CNN_N_ITERS)

    # 4. Time-to-tolerance tables
    print(f"\n{'='*70}")
    print("TIME-TO-TOLERANCE RESULTS")
    print(f"{'='*70}")

    rk4_ttt = time_to_tolerance(rk4_wt, rk4_res, TOLERANCES)
    cnn_ttt = time_to_tolerance(cnn_wt, cnn_res, TOLERANCES) if cnn_wt is not None else {}

    header = f"{'Tolerance':<12} {'Exact':>12} {'RK4':>12}"
    if cnn_ttt:
        header += f" {'CNN':>12}"
    print(header)
    print("-" * len(header))

    for tol in TOLERANCES:
        ex_str  = f"{t_exact:.4f}s" if res_exact <= tol else "  ✗"
        rk4_str = f"{rk4_ttt[tol]:.4f}s" if not np.isnan(rk4_ttt[tol]) else "  ✗"
        line = f"{tol:<12.0e} {ex_str:>12} {rk4_str:>12}"
        if cnn_ttt:
            cnn_str = f"{cnn_ttt[tol]:.4f}s" if not np.isnan(cnn_ttt.get(tol, float('nan'))) else "  ✗"
            line += f" {cnn_str:>12}"
        print(line)

    # 5. Plot
    outdir = get_versioned_outdir("tolerance")
    print(f"\nOutput directory: {outdir}")
    plot_tolerance_benchmark(t_exact, res_exact, rk4_wt, rk4_res, cnn_wt, cnn_res, TOLERANCES, outdir)

    # 6. Save JSON
    json_out = {
        'system': {'N': N, 'omega_c': omega_c, 'gamma': gamma, 'alpha': alpha},
        'tolerances': TOLERANCES,
        'exact': {'time': t_exact, 'residual': res_exact},
        'rk4': {
            'time_to_tolerance': {str(k): v for k, v in rk4_ttt.items()},
            'final_residual': float(rk4_res[-1]),
            'total_time': float(rk4_wt[-1]),
            'converged': rk4_conv,
        },
    }
    if cnn_ttt:
        json_out['cnn'] = {
            'time_to_tolerance': {str(k): (v if not np.isnan(v) else None) for k, v in cnn_ttt.items()},
            'final_residual': float(cnn_res[-1]),
            'total_time': float(cnn_wt[-1]),
        }
    json_path = os.path.join(outdir, 'tolerance_results.json')
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"Results saved to {json_path}")
    print("=" * 70 + "\n")
