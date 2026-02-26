"""
Enhanced CNN vs RK4 Comparison with Actual Steady State Training

This script provides a more complete comparison by:
1. Training a CNN to find the steady state of the Lindblad equation
2. Comparing the steady state accuracy between methods
3. Benchmarking computational performance
"""

import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap
from jax.example_libraries import optimizers
import flax.linen as nn
from jax.nn.initializers import normal, zeros
import matplotlib.pyplot as plt
from scipy.linalg import null_space
import math
import json
from functools import partial

# ============================================================================
# SYSTEM PARAMETERS
# ============================================================================

N = 60  # Reduced for faster CNN training
omega_c = 0.9
gamma = 0.3
alpha = 3
t_f = 20
dt = 0.01
t_list = np.arange(0, t_f, dt)

# ============================================================================
# OPERATORS
# ============================================================================

def destroy(N):
    return np.diag(np.sqrt(np.arange(1, N)), 1)

a = destroy(N)
ad = a.conj().T
n_op = ad @ a
H = omega_c * n_op
c = np.sqrt(gamma) * a

# ============================================================================
# LINDBLAD EQUATION
# ============================================================================

def lindblad_rhs_numpy(rho, H, c_ops):
    """Lindblad RHS using NumPy - for RK4"""
    commutator = -1j * (H @ rho - rho @ H)
    dissipator = np.zeros_like(rho, dtype=complex)
    for c_op in c_ops:
        dissipator += c_op @ rho @ c_op.conj().T - 0.5 * (c_op.conj().T @ c_op @ rho + rho @ c_op.conj().T @ c_op)
    return commutator + dissipator

def lindblad_rhs_jax(rho, H_jax, c_jax):
    """Lindblad RHS using JAX - for CNN training"""
    commutator = -1j * (H_jax @ rho - rho @ H_jax)
    # Single collapse operator version for efficiency
    dissipator = c_jax @ rho @ c_jax.conj().T - 0.5 * (c_jax.conj().T @ c_jax @ rho + rho @ c_jax.conj().T @ c_jax)
    return commutator + dissipator

def rk4_step(rho, H, c_ops, dt):
    k1 = lindblad_rhs_numpy(rho, H, c_ops)
    k2 = lindblad_rhs_numpy(rho + 0.5 * dt * k1, H, c_ops)
    k3 = lindblad_rhs_numpy(rho + 0.5 * dt * k2, H, c_ops)
    k4 = lindblad_rhs_numpy(rho + dt * k3, H, c_ops)
    return rho + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

def coherent_dm(N, alpha):
    vec = np.array([alpha**m / math.sqrt(math.factorial(m)) for m in range(N)], dtype=complex)
    vec *= np.exp(-0.5 * abs(alpha) ** 2)
    return np.outer(vec, vec.conj())

# ============================================================================
# CNN ANSATZ FOR DENSITY MATRIX
# ============================================================================

class DensityMatrixCNN(nn.Module):
    """
    CNN that directly parameterizes density matrix elements.
    Output is the log-amplitude for each (n,m) matrix element.
    """
    n_features: int = 16
    hidden_size: int = 32
    
    @nn.compact
    def __call__(self, n, m):
        """
        Args:
            n, m: Fock state indices (ket and bra)
        Returns:
            Complex log-amplitude for rho[n,m]
        """
        # One-hot encode the indices
        n_onehot = jax.nn.one_hot(n, N)
        m_onehot = jax.nn.one_hot(m, N)
        
        # Combine inputs
        x = jnp.concatenate([n_onehot, m_onehot], axis=-1)
        
        # Process through dense layers
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.relu(x)
        
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.relu(x)
        
        x = nn.Dense(features=self.hidden_size // 2)(x)
        x = nn.relu(x)
        
        # Output real and imaginary parts
        x = nn.Dense(features=2, 
                     kernel_init=normal(1e-2), 
                     bias_init=zeros)(x)
        
        x_re, x_im = x[..., 0], x[..., 1]
        
        return x_re + 1j * x_im


class SimpleDensityMatrixNN(nn.Module):
    """Simpler version: direct parameterization"""
    hidden_size: int = 64
    
    @nn.compact
    def __call__(self, indices):
        """
        Args:
            indices: [n, m] Fock state indices
        Returns:
            Complex amplitude for rho[n,m]
        """
        # Normalize indices
        x = indices / N
        
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.tanh(x)
        
        x = nn.Dense(features=self.hidden_size)(x)
        x = nn.tanh(x)
        
        x = nn.Dense(features=2, 
                     kernel_init=normal(1e-2),
                     bias_init=zeros)(x)
        
        # Use softplus to ensure positive definiteness (approximately)
        amplitude = jnp.exp(x[..., 0])  # Ensure positive
        phase = x[..., 1]
        
        return amplitude * jnp.exp(1j * phase)


# ============================================================================
# CNN TRAINING FOR STEADY STATE
# ============================================================================

def construct_density_matrix_from_nn(params, model, apply_fn):
    """Construct full density matrix from neural network"""
    rho = jnp.zeros((N, N), dtype=complex)
    
    for n in range(N):
        for m in range(N):
            indices = jnp.array([n, m], dtype=jnp.float32)
            element = apply_fn(params, indices)
            rho = rho.at[n, m].set(element)
    
    # Ensure Hermiticity
    rho = (rho + rho.conj().T) / 2
    
    # Normalize
    rho = rho / jnp.trace(rho)
    
    return rho


def steady_state_loss(params, model_apply, H_jax, c_jax):
    """
    Loss function: ||L[rho]||^2 where L is the Lindbladian superoperator
    We want L[rho] = 0 for the steady state
    """
    # Construct density matrix
    rho = construct_density_matrix_from_nn(params, None, model_apply)
    
    # Apply Lindbladian (using JAX version)
    L_rho = lindblad_rhs_jax(rho, H_jax, c_jax)
    
    # Loss is Frobenius norm squared
    loss = jnp.real(jnp.trace(L_rho.conj().T @ L_rho))
    
    # Add penalty for non-physical states
    trace_penalty = 10.0 * jnp.abs(jnp.trace(rho) - 1.0)**2
    
    # Add penalty for non-Hermiticity
    hermiticity_penalty = jnp.real(jnp.sum(jnp.abs(rho - rho.conj().T)**2))
    
    # Add penalty for negative eigenvalues (positivity)
    eigenvalues = jnp.linalg.eigvalsh(rho)
    positivity_penalty = 10.0 * jnp.sum(jnp.maximum(0, -eigenvalues)**2)
    
    total_loss = loss + trace_penalty + hermiticity_penalty + positivity_penalty
    
    return total_loss, {
        'lindblad_loss': loss,
        'trace_penalty': trace_penalty,
        'hermiticity_penalty': hermiticity_penalty,
        'positivity_penalty': positivity_penalty
    }


def train_cnn_steady_state(n_iterations=1000, learning_rate=1e-3):
    """Train CNN to find steady state"""
    print("="*70)
    print("Training CNN for Steady State")
    print("="*70)
    
    # Convert operators to JAX arrays
    H_jax = jnp.array(H, dtype=complex)
    c_jax = jnp.array(c, dtype=complex)
    
    # Initialize model
    model = SimpleDensityMatrixNN(hidden_size=64)
    
    # Initialize parameters
    rng = jax.random.PRNGKey(0)
    dummy_input = jnp.array([0.5, 0.5])
    params = model.init(rng, dummy_input)
    
    # Setup optimizer
    opt_init, opt_update, get_params = optimizers.adam(learning_rate)
    opt_state = opt_init(params)
    
    # JIT compile for speed
    @jit
    def loss_fn(params):
        return steady_state_loss(params, lambda p, x: model.apply(p, x), H_jax, c_jax)
    
    @jit
    def update(i, opt_state):
        params = get_params(opt_state)
        loss_val, loss_info = loss_fn(params)
        grads = grad(lambda p: loss_fn(p)[0])(params)
        return opt_update(i, grads, opt_state), loss_val, loss_info
    
    # Training loop
    losses = []
    start_time = time.time()
    
    print("\nTraining progress:")
    for i in range(n_iterations):
        opt_state, loss_val, loss_info = update(i, opt_state)
        losses.append(float(loss_val))
        
        if i % 100 == 0:
            print(f"Iter {i:4d}: Loss = {loss_val:.6e} | "
                  f"L[rho] = {loss_info['lindblad_loss']:.6e} | "
                  f"Trace = {loss_info['trace_penalty']:.6e}")
    
    training_time = time.time() - start_time
    
    # Extract final parameters
    final_params = get_params(opt_state)
    
    # Construct final density matrix (convert back to numpy for analysis)
    rho_cnn_jax = construct_density_matrix_from_nn(
        final_params, model, lambda p, x: model.apply(p, x)
    )
    rho_cnn = np.array(rho_cnn_jax)
    
    print(f"\nTraining completed in {training_time:.2f} seconds")
    print(f"Final loss: {losses[-1]:.6e}")
    
    return {
        'rho': rho_cnn,
        'losses': losses,
        'training_time': training_time,
        'params': final_params,
        'model': model
    }


# ============================================================================
# EXACT STEADY STATE
# ============================================================================

def compute_exact_steady_state():
    """Compute exact steady state"""
    print("Computing exact steady state...")
    
    # Build Liouvillian superoperator
    I = np.eye(N)
    L_super = -1j * (np.kron(H, I) - np.kron(I, H.T))
    L_super += gamma * (np.kron(a, a.conj()) - 0.5 * np.kron(ad @ a, I) - 0.5 * np.kron(I, (ad @ a).T))
    
    # Find null space
    ns = null_space(L_super)
    if ns.shape[1] > 0:
        rho_ss_vec = ns[:, 0]
        rho_ss = rho_ss_vec.reshape(N, N)
        rho_ss = rho_ss / np.trace(rho_ss)
        return rho_ss
    else:
        return np.zeros((N, N), dtype=complex)


# ============================================================================
# RK4 EVOLUTION
# ============================================================================

def run_rk4_evolution():
    """Run RK4 time evolution"""
    print("="*70)
    print("RK4 Time Evolution")
    print("="*70)
    
    rho_0 = coherent_dm(N, alpha)
    n_expect = []
    
    start_time = time.time()
    
    for t in t_list:
        n_expect.append(np.real(np.trace(n_op @ rho_0)))
        rho_0 = rk4_step(rho_0, H, [c], dt)
    
    computation_time = time.time() - start_time
    
    n_analytic = abs(alpha)**2 * np.exp(-gamma * t_list)
    error = np.mean(np.abs(np.array(n_expect) - n_analytic))
    
    print(f"Computation time: {computation_time:.4f} seconds")
    print(f"Mean error vs analytical: {error:.6e}")
    
    return {
        'time': t_list,
        'n_expect': np.array(n_expect),
        'n_analytic': n_analytic,
        'computation_time': computation_time,
        'mean_error': error,
        'final_rho': rho_0
    }


# ============================================================================
# COMPARISON METRICS
# ============================================================================

def compute_fidelity(rho1, rho2):
    """Fidelity between two density matrices"""
    rho1 = np.array(rho1)
    rho2 = np.array(rho2)
    
    # Compute sqrt(rho1) using eigendecomposition
    eigenvalues1, eigenvectors1 = np.linalg.eigh(rho1)
    eigenvalues1 = np.maximum(eigenvalues1, 0)  # Ensure non-negative
    sqrt_rho1 = eigenvectors1 @ np.diag(np.sqrt(eigenvalues1)) @ eigenvectors1.conj().T
    
    # Compute M = sqrt(rho1) @ rho2 @ sqrt(rho1)
    M = sqrt_rho1 @ rho2 @ sqrt_rho1
    
    # Compute sqrt(M)
    eigenvalues_M, eigenvectors_M = np.linalg.eigh(M)
    eigenvalues_M = np.maximum(eigenvalues_M, 0)  # Ensure non-negative
    
    # Fidelity = (sum of sqrt of eigenvalues)^2
    fidelity = np.sum(np.sqrt(eigenvalues_M)) ** 2
    return np.real(fidelity)


def trace_distance(rho1, rho2):
    """Trace distance between two density matrices"""
    diff = np.array(rho1) - np.array(rho2)
    eigenvalues = np.linalg.eigvalsh(diff @ diff.conj().T)
    return 0.5 * np.sum(np.sqrt(np.abs(eigenvalues)))


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_comprehensive_comparison(rk4_results, cnn_results, exact_rho):
    """Create comprehensive comparison plots"""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. RK4 time evolution
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(rk4_results['time'], rk4_results['n_expect'], 
             label='RK4', linewidth=2.5, color='orange')
    ax1.plot(rk4_results['time'], rk4_results['n_analytic'], '--',
             label='Analytical', linewidth=1.5, color='blue')
    
    # Add CNN steady state
    n_cnn = np.real(np.trace(n_op @ cnn_results['rho']))
    ax1.axhline(y=n_cnn, color='red', linestyle=':', linewidth=2,
                label=f'CNN steady state: <n>={n_cnn:.4f}')
    
    # Add exact steady state
    n_exact = np.real(np.trace(n_op @ exact_rho))
    ax1.axhline(y=n_exact, color='green', linestyle='-.', linewidth=2,
                label=f'Exact steady state: <n>={n_exact:.4f}')
    
    ax1.set_xlabel('Time t', fontsize=12)
    ax1.set_ylabel(r'$\langle \hat{n}(t) \rangle$', fontsize=12)
    ax1.set_title('Mean Photon Number Evolution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. CNN training loss
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.semilogy(cnn_results['losses'], linewidth=2, color='red')
    ax2.set_xlabel('Iteration', fontsize=11)
    ax2.set_ylabel('Loss', fontsize=11)
    ax2.set_title('CNN Training Loss', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. Exact steady state (real part)
    ax3 = fig.add_subplot(gs[1, 1])
    im3 = ax3.imshow(np.real(exact_rho), cmap='RdBu_r', aspect='auto')
    ax3.set_xlabel('m', fontsize=11)
    ax3.set_ylabel('n', fontsize=11)
    ax3.set_title('Exact Steady State (Re)', fontsize=12, fontweight='bold')
    plt.colorbar(im3, ax=ax3)
    
    # 4. CNN steady state (real part)
    ax4 = fig.add_subplot(gs[1, 2])
    im4 = ax4.imshow(np.real(cnn_results['rho']), cmap='RdBu_r', aspect='auto')
    ax4.set_xlabel('m', fontsize=11)
    ax4.set_ylabel('n', fontsize=11)
    ax4.set_title('CNN Steady State (Re)', fontsize=12, fontweight='bold')
    plt.colorbar(im4, ax=ax4)
    
    # 5. Difference matrix
    ax5 = fig.add_subplot(gs[2, 0])
    diff = np.abs(exact_rho - cnn_results['rho'])
    im5 = ax5.imshow(diff, cmap='hot', aspect='auto')
    ax5.set_xlabel('m', fontsize=11)
    ax5.set_ylabel('n', fontsize=11)
    ax5.set_title('|Exact - CNN| Error', fontsize=12, fontweight='bold')
    plt.colorbar(im5, ax=ax5)
    
    # 6. Diagonal elements comparison
    ax6 = fig.add_subplot(gs[2, 1])
    n_states = min(15, N)
    ax6.plot(np.real(np.diag(exact_rho)[:n_states]), 'o-', 
             label='Exact', linewidth=2, markersize=8)
    ax6.plot(np.real(np.diag(cnn_results['rho'])[:n_states]), 's--',
             label='CNN', linewidth=2, markersize=6)
    ax6.set_xlabel('Fock state n', fontsize=11)
    ax6.set_ylabel(r'$\rho_{nn}$ (population)', fontsize=11)
    ax6.set_title('Diagonal Elements', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Performance metrics
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    
    fidelity = compute_fidelity(exact_rho, cnn_results['rho'])
    trace_dist = trace_distance(exact_rho, cnn_results['rho'])
    
    metrics_text = f"""
    PERFORMANCE METRICS
    
    RK4:
      Time: {rk4_results['computation_time']:.3f} s
      Error: {rk4_results['mean_error']:.2e}
    
    CNN:
      Training: {cnn_results['training_time']:.3f} s
      Final loss: {cnn_results['losses'][-1]:.2e}
    
    Steady State Comparison:
      Fidelity: {fidelity:.6f}
      Trace distance: {trace_dist:.6f}
      
      <n> exact: {n_exact:.6f}
      <n> CNN: {n_cnn:.6f}
      Error: {abs(n_exact - n_cnn):.2e}
    """
    
    ax7.text(0.1, 0.5, metrics_text, fontsize=10, 
             verticalalignment='center', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.savefig('comprehensive_comparison.pdf', 
                dpi=300, bbox_inches='tight')
    print("\nComprehensive plot saved!")
    
    return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*70)
    print("CAVITY QED: COMPREHENSIVE CNN vs RK4 COMPARISON")
    print("="*70)
    print(f"\nSystem: N={N}, ω_c={omega_c}, γ={gamma}, α={alpha}")
    print(f"\nNote: CNN training may take a few minutes...")
    print(f"Constructing {N}x{N} density matrix on each iteration.")
    
    # 1. Compute exact steady state
    exact_rho = compute_exact_steady_state()
    n_exact = np.real(np.trace(n_op @ exact_rho))
    print(f"Exact steady state <n> = {n_exact:.6f}\n")
    
    # 2. Run RK4 evolution
    rk4_results = run_rk4_evolution()
    print()
    
    # 3. Train CNN for steady state (reduced iterations for faster demo)
    n_iters = 200  # Reduced from 500 for faster execution
    print(f"Training CNN with {n_iters} iterations (reduced for demo)")
    cnn_results = train_cnn_steady_state(n_iterations=n_iters, learning_rate=1e-3)
    print()
    
    # 4. Compare results
    fidelity = compute_fidelity(exact_rho, cnn_results['rho'])
    trace_dist = trace_distance(exact_rho, cnn_results['rho'])
    
    print("="*70)
    print("FINAL COMPARISON")
    print("="*70)
    print(f"\nSteady State Fidelity: {fidelity:.8f}")
    print(f"Trace Distance: {trace_dist:.8e}")
    
    n_cnn = np.real(np.trace(n_op @ cnn_results['rho']))
    print(f"\n<n> Exact:  {n_exact:.8f}")
    print(f"<n> CNN:    {n_cnn:.8f}")
    print(f"<n> Error:  {abs(n_exact - n_cnn):.8e} ({100*abs(n_exact - n_cnn)/n_exact:.3f}%)")
    
    print(f"\nComputation Times:")
    print(f"  RK4 evolution:  {rk4_results['computation_time']:.3f} s")
    print(f"  CNN training:   {cnn_results['training_time']:.3f} s")
    
    # 5. Create plots
    plot_comprehensive_comparison(rk4_results, cnn_results, exact_rho)
    
    # 6. Save detailed results
    results_dict = {
        'system': {
            'N': int(N), 'omega_c': float(omega_c), 
            'gamma': float(gamma), 'alpha': float(alpha)
        },
        'rk4': {
            'time': float(rk4_results['computation_time']),
            'error': float(rk4_results['mean_error']),
            'final_n': float(rk4_results['n_expect'][-1])
        },
        'cnn': {
            'training_time': float(cnn_results['training_time']),
            'final_loss': float(cnn_results['losses'][-1]),
            'steady_state_n': float(n_cnn)
        },
        'comparison': {
            'fidelity': float(fidelity),
            'trace_distance': float(trace_dist),
            'n_error': float(abs(n_exact - n_cnn))
        }
    }
    
    with open('comparison_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    print("\nResults saved to comparison_results.json")
    print("="*70 + "\n")
    
    return rk4_results, cnn_results, exact_rho


if __name__ == "__main__":
    rk4_results, cnn_results, exact_rho = main()