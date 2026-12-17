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

## More features than samples

The minimum-norm interpolator is `w = X⁺ y = Π β_T + X⁺ η`, where `Π = X⁺X` projects onto the row space of `X`, a uniformly random `n`-dimensional subspace of `R^p`.

- **Bias.** `β_T − Π β_T` is the part of `β_T` outside that subspace. Its expected squared norm is `s (1 − n/p)`: the model can only learn the `n/p` share of the signal that lies along directions the data span.
- **Variance.** `E‖X⁺η‖² = (u + σ²) · E tr((XXᵀ)⁻¹) = (u + σ²) · n / (p − n − 1)`, again an inverse Wishart mean, now for the `n × n` matrix `XXᵀ`, finite for `p ≥ n + 2`.

Together:

    risk = s (1 − n/p) + (u + σ²) (1 + n / (p − n − 1))

## Reading it

| Term | Below the threshold | Above the threshold |
|---|---|---|
| Bias | 0 (the visible signal is learned on average) | `s (1 − n/p)`: grows with `p`, but so does `s` |
| Variance | `(u + σ²) p / (n − p − 1)`: grows to infinity | `(u + σ²) n / (p − n − 1)`: falls from infinity |
| Unseen signal | `u`: shrinks as `p` grows | `u`: shrinks as `p` grows |

The peak is the variance term on both sides. Past the threshold, adding features (i) spreads the fitted noise over more directions, shrinking the variance, and (ii) moves signal from "unseen" to "seen".

## When does the second descent go lower than the first?

With the signal spread evenly, `s = r² p / D` and `u = r² (1 − p/D)`. At `p = D` the risk is `r² (1 − n/D) + σ² (1 + n / (D − n − 1))`. For `D` much larger than `n` this approaches `r² + σ²` from below only slowly; for moderate `D/n` (here 5) and small noise it is clearly below the best small model. With strong noise the right-hand side loses: fitting noise exactly is never free.

## Ridge

A penalty `λ‖w‖²` replaces `(XᵀX)⁻¹` by `(XᵀX + λI)⁻¹`, whose largest eigenvalue is at most `1/λ`. Nothing diverges, so there is no pole. The minimum-norm interpolator is the limit `λ → 0`.

## Why min-norm

Gradient descent on squared error started at `w = 0` only ever moves `w` within the row space of `X` (every gradient is a combination of the rows). Among all interpolating solutions exactly one lies in the row space, and it is the one of minimum norm. So "train to zero loss from a zero start" and "pseudo-inverse" are the same model.
