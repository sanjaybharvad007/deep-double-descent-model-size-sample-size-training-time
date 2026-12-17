# Where the formula comes from

## Setup

`y = xᵀβ + ε`, `x ~ N(0, I_D)`, `ε ~ N(0, σ²)`. The model regresses on the first `p` coordinates only. Split `β = (β_T, β_U)` into the part it sees and the part it does not, with `s = ‖β_T‖²` and `u = ‖β_U‖²`.

From the model's point of view the response is `x_Tᵀ β_T + η` with `η = x_Uᵀ β_U + ε`. Because the coordinates are independent, `η` is independent of `x_T` and has variance `u + σ²`. So this is a well-specified regression in `p` dimensions with noise variance `u + σ²`.

The test error of any weight vector `w` is `‖w − β_T‖² + u + σ²`.
