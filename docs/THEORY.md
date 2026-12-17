# Where the formula comes from

## Setup

`y = xᵀβ + ε`, `x ~ N(0, I_D)`, `ε ~ N(0, σ²)`. The model regresses on the first `p` coordinates only. Split `β = (β_T, β_U)` into the part it sees and the part it does not, with `s = ‖β_T‖²` and `u = ‖β_U‖²`.

From the model's point of view the response is `x_Tᵀ β_T + η` with `η = x_Uᵀ β_U + ε`. Because the coordinates are independent, `η` is independent of `x_T` and has variance `u + σ²`. So this is a well-specified regression in `p` dimensions with noise variance `u + σ²`.

The test error of any weight vector `w` is `‖w − β_T‖² + u + σ²`.

## Fewer features than samples

Ordinary least squares is unbiased with covariance `(u + σ²)(XᵀX)⁻¹`. For Gaussian `X` (n × p), `E[(XᵀX)⁻¹] = I / (n − p − 1)`, the mean of an inverse Wishart matrix, which exists only for `p ≤ n − 2`. So

    E‖w − β_T‖² = (u + σ²) · p / (n − p − 1)
    risk = (u + σ²) · (1 + p / (n − p − 1))

As `p → n` the denominator goes to zero: `XᵀX` is nearly singular with positive probability density, and the mean of its inverse diverges.
