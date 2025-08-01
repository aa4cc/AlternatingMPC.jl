# Alternating Optimization-based Model Predictive Control for Input-bilinear Systems

This Julia package implements a model predictive control (MPC) algorithm for discrete-time systems with bilinear input structure. The control input is separated into two channels `ϕ` and `ψ` that interact multiplicatively, i.e., the control input is modeled as `u = ϕ ⊗ ψ`.

The controller solves an alternating sequence of convex QPs to compute optimal input trajectories over a finite horizon.

## Problem setup

We consider the system:

```
xₖ₊₁ = A xₖ + B (ϕₖ ⊗ ψₖ)
yₖ   = C xₖ
```

The cost minimized over horizon `N` is:

```
J = ∑ₖ (yₖ - rₖ)ᵀ Q (yₖ - rₖ)
  + (ϕ₀ - ϕ₋₁)ᵀ R_ϕ (ϕ₀ - ϕ₋₁) + ∑ₖ (ϕₖ - ϕₖ₋₁)ᵀ R_ϕ (ϕₖ - ϕₖ₋₁)
  + (ψ₀ - ψ₋₁)ᵀ R_ψ (ψ₀ - ψ₋₁) + ∑ₖ (ψₖ - ψₖ₋₁)ᵀ R_ψ (ψₖ - ψₖ₋₁)
```

subject to input constraints:

```
ϕ_min ≤ ϕₖ ≤ ϕ_max
ψ_min ≤ ψₖ ≤ ψ_max
```

Here:

- `x_k ∈ ℝ^{n}` is the system state
- `ϕ_k ∈ ℝ^{mϕ}`, `ψ_k ∈ ℝ^{mψ}` are the two input vectors
- `y_k ∈ ℝ^{p}` is the output
- `N` is the prediction horizon


## Installation

```julia
] add https://github.com/aa4cc/AlternatingMPC.jl
```

## License

MIT License
