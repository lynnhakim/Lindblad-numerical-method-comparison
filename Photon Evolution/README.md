# CNN vs RK4 Comparison for Lindblad Dynamics

This project adapts the CNN (Convolutional Neural Network) implementation from the Heisenberg model to work with cavity QED systems, enabling direct comparison with traditional RK4 numerical integration.

## Overview

The project provides three main scripts for comparing neural quantum state (NQS) approaches with traditional numerical methods:

1. **`cnn_vs_rk4_cavity_comparison.py`** - Basic comparison framework
2. **`enhanced_cnn_rk4_comparison.py`** - Full implementation with CNN training
3. **`performance_benchmark.py`** - Systematic performance benchmarking

## Physical System

We study a driven-dissipative cavity QED system described by the Lindblad master equation:

```
dρ/dt = -i[H, ρ] + γ(aρa† - ½{a†a, ρ})
```

Where:
- **H** = ω_c a†a (cavity Hamiltonian)
- **γ** = cavity decay rate
- **a** = annihilation operator
- **ρ** = density matrix in Fock space

### Initial State
- Coherent state |α⟩ with amplitude α = 3
- Evolves to steady state under dissipation

## Methods Compared

### 1. RK4 (Runge-Kutta 4th Order)
- **Approach**: Direct numerical integration of Lindblad equation
- **Strengths**: 
  - Exact for given discretization
  - Well-established and reliable
  - Easy to implement
- **Weaknesses**:
  - Scales as O(N²) in memory (full density matrix)
  - Difficult to scale to large Hilbert spaces
  - No quantum structure exploitation

### 2. CNN/Neural Quantum States
- **Approach**: Parameterize density matrix with neural network, optimize to satisfy Lindblad equation
- **Strengths**:
  - Can exploit quantum symmetries
  - Potential for better scaling in large systems
  - Represents modern machine learning approach
- **Weaknesses**:
  - Requires training/optimization
  - More complex implementation
  - May have convergence issues

## Files Description

### Main Scripts

#### `cnn_vs_rk4_cavity_comparison.py`
Basic comparison framework that:
- Sets up the cavity QED system
- Implements RK4 evolution
- Defines CNN architecture for Fock space
- Provides structure for NetKet integration
- Computes analytical solutions for validation

**Usage:**
```python
python cnn_vs_rk4_cavity_comparison.py
```

**Output:**
- `cavity_comparison.pdf` - Visualization of results
- `cavity_comparison_results.json` - Numerical results

#### `enhanced_cnn_rk4_comparison.py`
Complete implementation with actual CNN training:
- Trains CNN to find steady state
- Compares accuracy with exact diagonalization
- Measures computational performance
- Comprehensive visualization

**Key Features:**
- Steady state optimization via gradient descent
- Fidelity and trace distance metrics
- Direct comparison of density matrices
- Training loss monitoring

**Usage:**
```python
python enhanced_cnn_rk4_comparison.py
```

**Output:**
- `comprehensive_comparison.pdf` - Multi-panel comparison
- `comparison_results.json` - Detailed metrics

#### `performance_benchmark.py`
Systematic benchmarking across system sizes:
- Multiple system sizes (N = 10, 15, 20, 25, ...)
- Computation time measurement
- Memory usage tracking
- Accuracy vs efficiency trade-offs
- Scalability analysis

**Usage:**
```python
python performance_benchmark.py
```

**Output:**
- `benchmark_results.pdf` - Performance plots
- `benchmark_results.csv` - Tabular data
- `benchmark_results.json` - Complete results

### Original Files (Reference)

- **`devOpen2dHeisenberg.py`** - Original 2D Heisenberg model implementation
- **`devOpenTFIsingRotated.py`** - 1D Ising model implementation
- **`dissDrivenChain.py`** - Dissipative chain dynamics
- **`RK4_Implementation.ipynb`** - Original RK4 implementation for cavity
- **`result.py`** - Results management utilities
- **`visualizer.py`** - Visualization tools

## System Requirements

### Dependencies
```bash
pip install numpy scipy matplotlib jax jaxlib flax netket pandas
```

### Versions (Recommended)
- Python >= 3.8
- NumPy >= 1.20
- JAX >= 0.3.0
- NetKet >= 3.0 (for full NQS implementation)

## Quick Start

### 1. Basic Comparison
```python
python cnn_vs_rk4_cavity_comparison.py
```
This runs RK4 evolution and shows where CNN would fit in.

### 2. Full Comparison with Training
```python
python enhanced_cnn_rk4_comparison.py
```
This actually trains the CNN and compares results.

### 3. Systematic Benchmark
```python
python performance_benchmark.py
```
This performs comprehensive benchmarking across system sizes.

## Results Interpretation

### Key Metrics

1. **Fidelity**: F = Tr(√(√ρ₁ ρ₂ √ρ₁))²
   - Measures similarity between density matrices
   - Range: [0, 1], with 1 being identical

2. **Trace Distance**: D = ½ Tr|ρ₁ - ρ₂|
   - Alternative distance measure
   - Range: [0, 1]

3. **Computation Time**: Wall-clock time for evolution/optimization

4. **Memory Usage**: Peak memory during computation

5. **Error in ⟨n⟩**: |⟨n⟩_method - ⟨n⟩_exact|
   - Directly compares expectation values

### Expected Performance

**For N = 20:**
- RK4: ~0.5s computation, very high accuracy (error < 10⁻⁶)
- CNN: ~5s training, moderate accuracy (error ~ 10⁻³ to 10⁻⁵)

**Scaling:**
- RK4: O(N²) time and memory
- CNN: Depends on parameterization, potentially better for large N

## Customization

### Changing System Parameters

Edit the parameters at the top of each script:

```python
N = 20          # Hilbert space dimension
omega_c = 0.9   # Cavity frequency
gamma = 0.3     # Decay rate
alpha = 3       # Initial coherent state amplitude
t_f = 20        # Evolution time
dt = 0.01       # Time step
```

### Modifying CNN Architecture

In the CNN classes, you can adjust:
- `n_features`: Number of convolutional features
- `hidden_size`: Size of dense layers
- Learning rate and optimization parameters

Example:
```python
class DensityMatrixCNN(nn.Module):
    n_features: int = 32  # Increase for more expressivity
    hidden_size: int = 128  # Larger hidden layer
```

### Benchmark Configuration

Modify the `BenchmarkConfig` class:
```python
config = BenchmarkConfig(
    system_sizes=[10, 15, 20, 25, 30],  # Test more sizes
    cnn_iterations=1000,  # More training iterations
    cnn_learning_rate=5e-4  # Adjust learning rate
)
```

## Adaptation from Heisenberg Model

The original CNN was designed for 2D Heisenberg spin systems. Key adaptations:

1. **Hilbert Space**: Spin-½ → Bosonic Fock space
2. **Operators**: Spin operators (σx, σy, σz) → Ladder operators (a, a†)
3. **Symmetries**: Translation + rotation → Fock space structure
4. **Dissipation**: Sigma-minus → Annihilation operator

### CNN Architecture Changes

**Original (Heisenberg):**
- 2D convolutions on spin lattice
- Periodic boundary conditions
- Translation invariance

**Adapted (Cavity QED):**
- 1D structure in Fock space
- Direct density matrix parameterization
- Hermiticity and positivity constraints

## Advanced Usage

### Time-Dependent Variational Principle (TDVP)

For true time evolution with CNN (not just steady state), implement TDVP:

```python
# Requires NetKet's time evolution infrastructure
from netket.experimental import TDVP

# This would enable:
# - Time-dependent CNN parameters
# - Adaptive time steps
# - Conservation of norm
```

### Parallel Computation

For larger systems, use JAX's parallelization:

```python
from jax import pmap

# Parallelize across multiple devices
computation = pmap(lambda x: cnn_forward(x))
```

## Troubleshooting

### Common Issues

1. **Memory Error with Large N**
   - Reduce system size
   - Use sparse representations
   - Increase system RAM

2. **CNN Not Converging**
   - Reduce learning rate
   - Increase training iterations
   - Try different initialization

3. **RK4 Numerical Instability**
   - Reduce time step dt
   - Check for nan/inf values
   - Verify operator construction

## Future Enhancements

Potential improvements:
1. Implement full TDVP for time evolution
2. Add GPU acceleration
3. Incorporate symmetries explicitly
4. Test on larger system sizes
5. Compare with other methods (Tensor Networks, QuTiP)

## References

1. NetKet documentation: https://netket.readthedocs.io/
2. Lindblad equation: Breuer & Petruccione, "Theory of Open Quantum Systems"
3. Neural quantum states: Carleo & Troyer, Science 355, 602 (2017)

## Citation

If you use this code, please cite:
- Original NetKet implementation
- Original RK4 comparison work
- Relevant physics papers on Lindblad dynamics

## License

[Specify license here]

## Contact

For questions or issues, please open an issue on the repository or contact the authors.

---

**Last Updated**: February 2026
**Version**: 1.0
