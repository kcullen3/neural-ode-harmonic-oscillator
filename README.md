# Neural ODE for Simple Harmonic Oscillator Dynamics

**Author:** Keigan Cullen  
**Institution:** UMass Dartmouth — Computational Physics Research  
**Last Run:** November 1, 2022  

---

## Overview

This project implements a **Neural Ordinary Differential Equation (Neural ODE)** framework in Julia to learn the governing dynamics of a simple harmonic oscillator (SHO) from simulated trajectory data — without being given the underlying physics.

The core idea: replace the analytic force term in the equations of motion with a neural network, then train that network to reproduce the correct oscillatory behavior using mini-batch gradient descent. After training, the network has implicitly learned to approximate `-k*X` — the restoring force — purely from observing position and momentum trajectories over time.

This is a clean, minimal implementation of a technique with far-reaching implications: the same framework can be applied to any dynamical system where the governing equations are partially unknown or too complex to derive from first principles.

---

## Scientific Context

### What Is a Neural ODE?
A Neural ODE embeds a neural network directly inside a differential equation solver. Rather than predicting outputs directly, the network parameterizes the *rate of change* of a system — and a numerical integrator evolves the system forward in time. The network is trained by differentiating through the ODE solver itself using adjoint sensitivity methods.

This approach, formalized by Chen et al. (2018), bridges classical physics simulation with modern deep learning. It's particularly powerful for:
- Learning unknown dynamics from data
- Physics-informed machine learning
- Modeling complex systems where analytic forms are unavailable

### The Simple Harmonic Oscillator as a Testbed
The SHO — a mass on a spring — is one of the most fundamental systems in physics. Its exact solution is known analytically, making it an ideal testbed: we can precisely measure how well the neural network recovers the true dynamics, and verify convergence quantitatively.

The equations of motion are:

```
dX/dt = P
dP/dt = -k * X
```

In this project, the `-k * X` force term is **replaced by a neural network** and learned from data.

---

## Implementation

### Architecture
- **Input:** Position `X(t)` (scalar)
- **Hidden layer:** 2 neurons, ReLU activation
- **Output:** Predicted force (scalar)
- **ODE solver:** 4th-order Runge-Kutta (RK4) via `OrdinaryDiffEq.jl`
- **Autodiff:** Zygote (reverse-mode) via `SciMLSensitivity.jl`
- **Optimizer:** ADAM (lr = 0.2), mini-batch via `Flux.DataLoader`

### Training Protocol
Three progressive runs were used to observe convergence behavior:

| Run | Iterations | Purpose |
|-----|-----------|---------|
| 1   | 10        | Baseline — verify training loop |
| 2   | 100       | Intermediate convergence check |
| 3   | 600       | Full training run |

Loss is defined as mean squared error between the NN-predicted trajectory and the ground-truth RK4 solution of the analytic SHO.

---

## Dependencies

Built on the [SciML (Scientific Machine Learning)](https://sciml.ai/) ecosystem for Julia:

```
Julia 1.x
Flux.jl
Optimization.jl
OptimizationOptimisers.jl
OrdinaryDiffEq.jl
DiffEqSensitivity.jl
SciMLSensitivity.jl
DifferentialEquations.jl
Optim.jl
IterTools.jl
Plots.jl
```

To install all dependencies, uncomment and run the `Pkg.add` block at the top of `SHO-Neural-ODE.jl`.

---

## Usage

```bash
julia SHO-Neural-ODE.jl
```

Or open in a Julia REPL / Jupyter notebook with the IJulia kernel. Key parameters are set in Section 3:

| Parameter  | Description                  | Default    |
|------------|------------------------------|------------|
| `model_params` | `[k, A, phi]` — spring constant, amplitude, phase | `[1, 1, 0]` |
| `datasize` | Number of training time steps | 100 |
| `tspan`    | Integration time span        | `(0, 0.25π)` |
| `maxiters3`| Full training iterations     | 600 |

---

## Results

After 600 ADAM iterations, the neural network recovers the oscillatory trajectory with visually strong agreement against the exact analytic solution. Loss progression across runs demonstrates clear convergence, validating both the training loop and the neural ODE architecture.

The final callback produces a side-by-side plot of the exact SHO position and the Neural ODE prediction across the full time span.

---

## Academic Context

Developed during my senior year at UMass Dartmouth as part of my computational physics research. This project was an independent exploration of the intersection between physics simulation and machine learning — at the time, Neural ODEs were a relatively new technique (Chen et al., NeurIPS 2018) and SciML was an emerging framework.

**Skills demonstrated:**
- Scientific machine learning (Neural ODEs, physics-informed ML)
- Numerical ODE integration (RK4, adjoint sensitivity methods)
- Gradient-based optimization (ADAM, mini-batch training)
- Julia + SciML ecosystem
- High-performance scientific computing

---

## References

- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). *Neural Ordinary Differential Equations.* NeurIPS 2018. [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)
- [SciML Documentation](https://sciml.ai/)
- [Optimization.jl Mini-Batch Tutorial](https://optimization.sciml.ai/dev/tutorials/minibatch/)
- [Flux.jl](https://fluxml.ai/)

---

*Part of a broader body of work applying computational methods to physics research at UMass Dartmouth.*
