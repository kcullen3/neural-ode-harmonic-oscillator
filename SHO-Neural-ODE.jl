# =============================================================================
# SHO-Neural-ODE.jl
# =============================================================================
# Author:      Keigan Cullen
# Institution: UMass Dartmouth — Computational Physics Research
# Date:        November 1, 2022
#
# Description:
#   A Neural ODE framework that learns the dynamics of a simple harmonic
#   oscillator (SHO) from simulated trajectory data. A neural network replaces
#   the analytic force term (-k*x) in the equations of motion, and is trained
#   via mini-batch gradient descent (ADAM) to recover the correct oscillatory
#   behavior from scratch.
#
#   The project demonstrates that a physics-informed neural network can
#   approximate governing equations of motion without being given the
#   underlying physics explicitly — a technique with broad implications for
#   modeling complex or unknown dynamical systems.
#
#   Designed to run on an HPC cluster (Julia + SciML ecosystem).
#   Reference: https://optimization.sciml.ai/dev/tutorials/minibatch/
#
# Dependencies (uncomment block below on first run):
#=
import Pkg; Pkg.add("Flux")
import Pkg; Pkg.add("Optimization")
import Pkg; Pkg.add("OptimizationOptimisers")
import Pkg; Pkg.add("OrdinaryDiffEq")
import Pkg; Pkg.add("DiffEqSensitivity")
import Pkg; Pkg.add("Optim")
import Pkg; Pkg.add("IterTools")
import Pkg; Pkg.add("DifferentialEquations")
import Pkg; Pkg.add("Plots")
import Pkg; Pkg.add("SciMLSensitivity")
=#
# =============================================================================

using Flux, Optimization, OptimizationOptimisers, OrdinaryDiffEq, DiffEqSensitivity
using Optim, DifferentialEquations, Plots, SciMLSensitivity
using IterTools: ncycle

# =============================================================================
# Section 1: Core Functions
# =============================================================================

function ExactSol(model_params, t)
    """
    Computes the exact analytic solution for the simple harmonic oscillator
    at a single time value.

    model_params = [k, A, phi]  (spring constant, amplitude, phase angle)
    t            = single time value

    Returns: (X, P) — position and momentum
    """
    k, A, phi = model_params[1], model_params[2], model_params[3]

    X = A * exp(1.0im * (sqrt(k) * t + phi))
    P = 1.0im * sqrt(k) * A * exp(1.0im * (sqrt(k) * t + phi))

    return real(X), real(P)
end

# -----------------------------------------------------------------------------

function U_t(U, model_params, t)
    """
    Defines the analytic system of ODEs for the simple harmonic oscillator.
    Used to generate ground-truth training data.

    U[1] = X(t)  — position
    U[2] = P(t)  — momentum
    model_params = [k, A, phi]
    """
    X, P = U
    k = model_params[1]
    return [P, -k * X]
end

# -----------------------------------------------------------------------------

function SHONNModel(u, model_params, t; NN=nothing, NN_params=nothing)
    """
    Defines the neural ODE system. The force term (-k*X) is replaced by
    the output of a neural network, which the model must learn from data.

    u[1] = X(t)  — position
    u[2] = P(t)  — momentum

    When NN is nothing, the force term is zeroed (untrained baseline).
    When NN is provided, the network predicts the force from position alone.
    """
    X, P = u

    if isnothing(NN)
        nn = 0
    else
        # u[1:1] returns a 1-element array (required by Flux Dense layer input)
        nn = re(NN_params)(u[1:1])
    end

    dx_nn = P
    dp_nn = nn[1]   # Neural network output replaces the analytic -k*X term

    return [dx_nn, dp_nn]
end

function ODE_NN_model(u, p, t)
    """
    Wrapper for SHONNModel used as the ODE function in ODEProblem.
    Updates NN parameters during optimization.
    """
    return SHONNModel(u, nothing, t, NN=NN, NN_params=p)
end

# =============================================================================
# Section 2: Neural Network Architecture
# =============================================================================
# A minimal two-layer feedforward network: input is position X (scalar),
# output is the predicted force (scalar). Architecture kept deliberately
# simple to demonstrate the concept cleanly.
#
# Flux.Chain:        Composes layers sequentially.
# Flux.Dense:        Fully connected layer: y = σ(Wx + b)
# Flux.destructure:  Flattens all trainable parameters to a vector
#                    and returns the inverse reconstruction function.

NN = Chain(Dense(1, 2, relu), Dense(2, 1))

NN_params, re = Flux.destructure(NN)   # NN_params = parameter vector, re = reconstruction function
NN_params0 = NN_params .* 0;           # Zero-initialized parameters (untrained baseline)

# =============================================================================
# Section 3: Problem Parameters & Ground Truth Data
# =============================================================================

model_params = [1, 1, 0]   # k=1 (spring constant), A=1 (amplitude), phi=0 (phase)

X0, P0 = ExactSol(model_params, 0)
U0 = [X0, P0]

datasize = 100
tspan = (0.0f0, 0.25f0 * pi)
tsteps = range(tspan[1], tspan[2], length=datasize)
dt_data = tsteps[2] - tsteps[1]

# Solve the analytic ODE to produce training data:
SHO_prob = ODEProblem(U_t, U0, tspan, model_params)
SHO_sol = Array(solve(SHO_prob, RK4(), saveat=tsteps))   # Ground truth: [X(t), P(t)]

# Set up the neural ODE problem with initial (untrained) NN parameters:
prob_nn = ODEProblem(ODE_NN_model, U0, tspan, NN_params)

# =============================================================================
# Section 4: Loss Function & Callback
# =============================================================================

function predict(fullp, time_batch)
    """Integrates the neural ODE forward in time using current NN parameters."""
    return Array(solve(prob_nn, RK4(), p=fullp, saveat=time_batch))
end

function loss(fullp, batch, time_batch)
    """
    Mean squared error between NN-predicted trajectory and ground truth.
    Prints loss at each evaluation.
    """
    pred = predict(fullp, time_batch)
    l = sum(abs2, batch .- pred)
    println("loss: ", l)
    return l, pred
end

callback = function (NN_params, l, pred; doplot=false)
    """
    Callback executed after each optimization step.
    Optionally plots the NN prediction against the ground truth trajectory.
    """
    NN_pred = Array(solve(
        prob_nn, RK4(),
        u0=U0, p=NN_params,
        saveat=tsteps, dt=dt_data, adaptive=false
    ))

    if doplot
        pl = plot(SHO_sol[1, :], label="X — Exact SHO")
        plot!(pl, NN_pred[1, :], label="X — Neural ODE")
        display(plot(pl))
    end

    return false
end

# =============================================================================
# Section 5: Optimization Setup (Mini-Batch)
# =============================================================================
# Mini-batch gradient descent with ADAM optimizer.
# The DataLoader splits the trajectory into batches; the optimizer iterates
# over them to train the neural network parameters.
#
# Flux.DataLoader:       Yields mini-batches of (data, time) pairs.
# OptimizationFunction:  Wraps the loss with automatic differentiation (Zygote).
# OptimizationProblem:   Defines the minimization target.

train_loader = Flux.Data.DataLoader((SHO_sol, tsteps); batchsize=datasize)

func = (θ, p, SHO_sol, tspan) -> loss(θ, SHO_sol, tspan)
optfunc = OptimizationFunction(func, Optimization.AutoZygote())
optprob = OptimizationProblem(optfunc, NN_params)

# Evaluate and visualize initial (untrained) loss:
l0 = loss(NN_params, train_loader.data[1], train_loader.data[2])[1]
tmp = nothing
callback(NN_params, l0, tmp; doplot=true)

# =============================================================================
# Section 6: Training — Progressive Iteration Runs
# =============================================================================
# Three training runs with increasing iteration counts to observe convergence.
# ADAM learning rate: 0.2

# Run 1 — Quick pass (10 iterations):
maxiters = 10
res1 = Optimization.solve(optprob, Optimisers.ADAM(0.2), ncycle(train_loader, maxiters), callback=callback)
lf = loss(res1, train_loader.data[1], train_loader.data[2])[1]

# Run 2 — Medium run (100 iterations):
maxiters2 = 100
res2 = Optimization.solve(optprob, Optimisers.ADAM(0.2), ncycle(train_loader, maxiters2), callback=callback)
l2 = loss(res2, train_loader.data[1], train_loader.data[2])[1]

# Run 3 — Full run (600 iterations):
maxiters3 = 600
res3 = Optimization.solve(optprob, Optimisers.ADAM(0.2), ncycle(train_loader, maxiters3), callback=callback)
l3 = loss(res3, train_loader.data[1], train_loader.data[2])[1]

# Loss summary:
println("Initial loss                          = ", l0)
println("Final loss ($(maxiters) iterations)   = ", lf)
println("Final loss ($(maxiters2) iterations)  = ", l2)
println("Final loss ($(maxiters3) iterations)  = ", l3)

# Final visualization — trained NN vs exact SHO:
callback(res3, l3, tmp; doplot=true)
