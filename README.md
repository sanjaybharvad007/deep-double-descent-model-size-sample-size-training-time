# Deep Double Descent: Model Size, Sample Size and Training Time

**Where "bigger models overfit" stops being true. The test-error peak at the interpolation threshold, derived exactly for linear regression, reproduced by simulation to two decimals, measured with random features on real images, decomposed into bias and variance, and then looked for, and mostly not found, in small neural networks.**

![Linear regression: two descents](results/figures/fig1_linear.png)

Classical statistics says a model should be large enough to fit the pattern and no larger, or it will fit the noise. Modern networks have far more parameters than training examples, fit their training data perfectly, and generalise anyway. *Double descent* (Belkin et al., 2019; Nakkiran et al., 2019 at OpenAI) reconciles the two: test error falls, rises to a peak exactly where the model becomes just able to fit the training set, and then falls again, often lower than before.

This repository studies the effect from the ground up:

1. **Linear regression**, where the whole curve has a closed form, checked by simulation.
2. **Random features on real images**, where the model size can be dialled through the threshold.
3. **Small neural networks**, where the published effect is strongest with label noise and large models, and where an honest attempt at small scale mostly fails to find it.

NumPy for parts 1 and 2; PyTorch for part 3. About 700 lines including 32 tests.

| Question | Measured answer |
|---|---|
| Is there really a peak? | Yes. With 40 samples, error is 1.15 with 2 features, 32 with 38, and 0.93 with 200. |
| Does theory predict it? | To within a few percent at every model size tried; the exact error is infinite at 39 to 41 features. |
| Can more data hurt? | Yes. A 40-feature model has error 1.95 with 20 samples and 32 with 38 samples. |
| Does it happen on real data? | With 300 digit images, test error is 9% at 114 random features, 65% at 300, and 2.8% at 6,000. |
| What causes it? | Variance. At the threshold it is 95% of the error, and 1,100 times larger than at a third of the threshold. |
| What removes it? | A ridge penalty (79% → 6.5% at the peak) or stopping training early. |
| Do small neural networks show it? | No. Test error falls steadily with width, and falls then rises with training time, with no second descent. |

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Why there is a peak](#2-why-there-is-a-peak)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **The exact formula and 2,000 simulated trials agree** at every model size outside the three sizes where the formula is infinite: 2.08 against 2.05, 9.10 against 9.02, 4.60 against 4.68, 0.93 against 0.93. | §4.1 |
| 2 | **The largest model is the best one.** With the signal spread over 200 features, using all 200 (five times more than there are samples) gives 0.93; the best model below the threshold gives 1.15. | §4.1 |
| 3 | **Label noise raises the peak and everything after it**, but the peak exists with no noise at all (32 at 38 features): the features the model cannot see act as noise. | §4.1 |
| 4 | **Sample-wise double descent is the same peak seen from the other axis.** For a 40-feature model, 5 samples (1.21) beat 60 samples (2.78). | §4.3 |
| 5 | **A ridge penalty removes the peak entirely**; with the best penalty at each size, the curve falls monotonically from 1.10 to 0.92. | §4.2 |
| 6 | **On digits the peak sits exactly at "features = training images"** and moves with it: at 155 features for 150 images, 300 for 300, and between 525 and 711 for 600. | §4.4 |
| 7 | **The weights blow up at the peak**: norm 22,000 at 300 features against 330 at 114 and 60 at 6,000. | §4.4 |
| 8 | **The peak is variance.** Bias squared goes 0.024 → 5.4 → 0.012 through the threshold; variance goes 0.088 → 100 → 0.020. | §4.5 |
| 9 | **Averaging ten models helps away from the peak and not at it** (48% against 79% at the peak; 7% against 13% before it). A small ridge penalty does far more. | §4.4 |
| 10 | **In one-hidden-layer networks there is no peak.** With 20% wrong labels test error falls from 78% at 1 unit to 20% at 1,024, passing the point where training error reaches zero (5 units) without rising. | §4.6 |
| 11 | **Over training time those networks show ordinary overfitting**: with 32 units or more the best test error (11% to 12%) comes within 10 to 50 steps, and by 20,000 steps it is 24% to 30%. No second descent. | §4.6 |

---

## 2. Why there is a peak

Take `n` training points and a linear model with `p` features, fitted by least squares.

- **`p < n`**: more equations than unknowns. The fit averages over noise; as `p` approaches `n` there is less and less averaging.
- **`p = n`**: exactly as many unknowns as equations. There is one solution and it passes through every training point, noise included. If the feature matrix is nearly singular, as random square matrices often are, that solution has enormous weights.
- **`p > n`**: infinitely many solutions fit exactly. Least squares by pseudo-inverse (and gradient descent from zero) picks the one with the *smallest weights*. Each extra feature gives more ways to fit the data with small weights, so the chosen solution gets smoother.

So the danger is not "too many parameters". It is "just barely enough parameters". Past that point, the preference for small weights is a regulariser that gets stronger with size.

For Gaussian features the expected test error is known exactly (Belkin, Hsu, Xu, 2020). With the truth spread over `D` features, the model seeing `p` of them, `s` the squared norm of the part it sees, `u` of the part it does not, and noise variance `σ²`:

    p ≤ n − 2:   (u + σ²) · (1 + p / (n − p − 1))
    p ≥ n + 2:   s · (1 − n/p) + (u + σ²) · (1 + n / (p − n − 1))
    otherwise:   infinite

Both branches have a pole at `p = n`. Derivation sketch and the bias-variance reading: [`docs/THEORY.md`](docs/THEORY.md).

---

## 3. Setup

- **Linear problem.** 40 training samples; inputs are 200 independent standard normal features; the truth weights all 200 equally (total squared norm 1); label noise variance 0, 0.1 or 0.5. The model uses the first `p` features. Predicting zero scores 1 + noise. 2,000 random trials per point.
- **Random features on digits.** scikit-learn digits; 500 fixed test images; 150, 300 or 600 training images. Features are `ReLU(Wx + b)` with random `W` and `b`; the model is least squares onto one-hot labels, classifying by the largest output. 0%, 10% or 20% of training labels are replaced by a wrong digit. 5 seeds.
- **Neural networks.** One hidden ReLU layer of 1 to 1,024 units, cross-entropy, full-batch Adam, 4,000 steps (20,000 for the training-time study), 300 training images, 3 seeds.

---

## 4. Results

Full tables: [`results/tables.md`](results/tables.md).

### 4.1 Linear regression: model size

The figure at the top. Noise variance 0.1:

| Features used | 2 | 20 | 35 | 38 | 42 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Simulated | 1.15 | 2.08 | 9.10 | 32.5 | 35.5 | 4.60 | 1.31 | 0.93 |
| Formula | 1.15 | 2.05 | 9.02 | 35.5 | 36.5 | 4.68 | 1.31 | 0.93 |

- **Below the threshold every added feature makes things worse** here, because the signal per feature is weak (1/200 of the total) and each one costs a degree of freedom. The best "classical" model is the smallest.
- **Above the threshold every added feature makes things better**, and from about 150 features on the model beats predicting zero (1.10), which no model below the threshold does.
- **Agreement is weakest right beside the pole** (32.5 against 35.5), where the distribution of the error has such a heavy tail that 2,000 trials do not pin down its mean.

Effect of label noise at four sizes:

| Noise variance | 2 features | 38 | 100 | 200 |
|---:|---:|---:|---:|---:|
| 0 | 1.04 | 32.0 | 1.14 | 0.80 |
| 0.1 | 1.15 | 32.5 | 1.31 | 0.93 |
| 0.5 | 1.57 | 49.7 | 1.98 | 1.43 |

### 4.2 Ridge regression

![Ridge and sample-wise](results/figures/fig2_ridge_and_samples.png)

At exactly 40 features (the threshold):

| Penalty | none | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---:|---:|---:|---:|---:|---:|
| Test error | 245,000 | 32.5 | 9.3 | 3.3 | 1.48 | 1.08 |

The peak is a property of *unregularised* fitting. With the penalty chosen best at each size the error is 1.10 at 5 features, 1.08 at 40 and 0.92 at 200: monotone. On this problem the best penalty is the largest tried at every size but one, because the signal is weak; that is specific to the setup.

### 4.3 More data

Right panel above. A model with 40 features:

| Training samples | 5 | 10 | 20 | 30 | 38 | 42 | 50 | 60 | 80 | 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No penalty | 1.21 | 1.36 | 1.95 | 3.99 | 32.1 | 32.9 | 4.93 | 2.78 | 1.81 | 1.20 |
| Ridge penalty 10 | 1.15 | 1.21 | 1.33 | 1.42 | 1.47 | 1.49 | 1.49 | 1.45 | 1.37 | 1.15 |

From 5 to 38 samples, every additional sample makes the unregularised model worse. It takes 160 samples to get back to where 5 were. With a penalty the bump is almost gone, though even then 5 samples match 160.

### 4.4 Random features on real images

![Random features on digits](results/figures/fig3_random_features.png)

300 training images. Test error:

| Random features | 10 | 62 | 114 | 200 | 270 | 300 | 330 | 420 | 965 | 6,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean labels | 52.7% | 12.7% | 9.0% | 11.2% | 24.0% | 65.3% | 36.8% | 12.2% | 3.9% | 2.8% |
| 10% wrong | 53.8% | 16.2% | 12.9% | 21.9% | 44.1% | 78.8% | 64.8% | 31.7% | 12.8% | 10.0% |
| 20% wrong | 56.1% | 19.6% | 21.9% | 33.1% | 57.2% | 81.8% | 70.8% | 47.1% | 26.0% | 19.8% |

- **Same shape as the theory**, on real data with a non-linear model and a classification loss.
- **With clean labels the second descent goes much lower than the first** (2.8% against 9.0%). With 20% wrong labels it only gets back to where it was (19.8% against 16.8% at the best small size): a model that fits every wrong label pays for it.
- **Training error reaches zero at 270 features**, slightly before the peak, and stays there. Everything to the right of the peak fits the training data, wrong labels included, perfectly.

Flattening it (10% wrong labels):

| Random features | 114 | 300 | 965 | 6,000 |
|---|---:|---:|---:|---:|
| No penalty | 12.9% | 78.8% | 12.8% | 10.0% |
| Average of 10 models | 7.4% | 47.6% | 8.6% | 8.4% |
| Ridge penalty 0.001 | 12.0% | 15.4% | 9.5% | 8.4% |
| Ridge penalty 0.1 | 9.0% | 6.5% | 6.0% | 5.5% |

### 4.5 Bias and variance

![Bias and variance](results/figures/fig5_bias_variance.png)

Twenty independent training sets and feature draws per size, same test images:

| Random features | 30 | 100 | 200 | 270 | 300 | 330 | 600 | 6,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bias squared | 0.037 | 0.024 | 0.024 | 0.32 | 5.4 | 0.053 | 0.015 | 0.012 |
| Variance | 0.021 | 0.088 | 0.18 | 5.7 | 100 | 0.78 | 0.063 | 0.020 |

- **Bias falls from left to right** (0.037 to 0.012) apart from a spike at the threshold: the average model keeps improving with size, as the classical picture says.
- **Variance is the whole story of the peak**, and after it variance *falls* with size, which the classical picture does not say.

### 4.6 Neural networks

![Neural networks](results/figures/fig4_networks.png)

Width, 4,000 steps (test error):

| Hidden units | 1 | 3 | 5 | 6 | 8 | 16 | 64 | 256 | 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean labels | 76.1% | 48.7% | 11.1% | 14.6% | 8.9% | 6.2% | 5.7% | 5.9% | 4.8% |
| 20% wrong | 77.9% | 59.5% | 48.4% | 48.0% | 43.3% | 32.1% | 27.4% | 22.6% | 19.7% |
| 20% wrong, stopped at 200 steps | 78.7% | 51.4% | 32.1% | 31.0% | 30.7% | 30.2% | 26.1% | 21.7% | 19.3% |

Training error reaches zero at 5 units in both cases. With clean labels there is a blip at 6 units (14.6% between 11.1% and 11.7%), which with three seeds I would not call a peak. With wrong labels there is none: error simply keeps falling.

Training time, 20% wrong labels:

| Hidden units | Best test error | Reached at step | At step 20,000 |
|---:|---:|---:|---:|
| 8 | 21.1% | 250 | 37.1% |
| 32 | 11.7% | 50 | 29.9% |
| 128 | 12.5% | 20 | 28.4% |
| 512 | 11.9% | 10 | 24.1% |

The networks learn the true pattern in the first tens of steps, then spend the remaining thousands memorising the wrong labels. Test error rises and levels off; it does not come back down.

What the networks do share with the other two models: beyond the threshold, larger is better, and early stopping or regularisation beats fitting to the end.

---

## 5. What did not work

- **Neural-network double descent did not appear**, model-wise or epoch-wise. The published results (Nakkiran et al.) use ResNets and transformers on tens of thousands of images, over thousands of epochs, and note that the effect is weak or absent without label noise. One hidden layer on 300 images is evidently not enough. I report the absence instead of tuning until something peak-shaped appeared.
- **The bias-variance experiment was wrong the first time.** Bias came out flat at 0.09, the variance of a one-hot label, at every size. The "same test set" was not the same: the data loader chose test images from a seeded shuffle, so each of the 20 runs predicted different images and their average was noise. The loader now holds out the same 500 images whatever the seed, and a test checks it.
- **A bias of 6 × 10¹⁷ at 30 features** in the next attempt: one draw had a feature that was almost, but not exactly, constant across the training set, and the pseudo-inverse divided by its tiny singular value. Singular values below 10⁻⁸ of the largest are now dropped.
- **The first random features were nearly linear.** With inputs scaled to [−0.3, 0.7] the pre-activations were dominated by the bias term, so half the features were always off and the rest always on. The feature matrix had rank far below its width and the peak appeared at 400 features instead of 300. Standardising the inputs fixed the rank and moved the peak to the threshold.
- **I ran the tests of the next project while this one was computing**, on a two-core machine. Its test suite took ten minutes instead of eight seconds.

---

## 6. Limitations

- **The linear theory is for Gaussian features and a particular kind of misspecification.** Other feature distributions change the constants, not the pole.
- **One small dataset** (digits, 8×8) for the real-data parts.
- **The neural networks are tiny**, with one architecture, one optimiser and at most 20,000 full-batch steps. The negative result is about this regime only.
- **No convolutional or transformer models**, which are where deep double descent was demonstrated.
- **Random-feature results average 5 seeds**; near the peak the error varies a great deal between seeds.
- **The ridge penalty is chosen from a short grid**, with knowledge of the test error ("best at each size" is an oracle).
- **Only squared loss for the linear and random-feature models.**

---

## 7. Reproducing

Requirements: Python 3.10 or later, NumPy, PyTorch (CPU), scikit-learn (for the digits), Matplotlib, pytest.

```bash
pip install -r requirements.txt
python3 -m pytest -q               # 32 tests, about 10 seconds
python3 experiments/run_all.py     # about 9 minutes on two cores (13 if anything else is running)
python3 scripts/report.py
python3 examples/peak.py
```

`--quick` runs a reduced version in a few seconds. Everything is seeded.

---

## 8. Repository layout

```
dd/
  linear.py     minimum-norm and ridge least squares; the simulated risk
  theory.py     the exact risk formula
  features.py   random-feature classifiers, ensembles, bias-variance decomposition
  data.py       digits with a fixed test set and optional wrong labels
  nets.py       one-hidden-layer networks and their training curves
experiments/
  run_all.py    seven experiments
scripts/
  report.py     figures and tables
examples/       the peak in ten lines
tests/          32 tests
results/        measurements, tables, figures
docs/
  THEORY.md          where the formula comes from
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

- **Simulation equals the formula** within 8% at six model sizes and two noise levels; the formula is infinite at the threshold and reduces to the noise level with unlimited data.
- **Minimum-norm fit**: equals ordinary least squares below the threshold; above it, fits exactly, has smaller norm than other exact fits, and has no component outside the span of the data.
- **Ridge**: both computational forms agree, it tends to the minimum-norm fit as the penalty vanishes, and it removes the peak.
- **"More data hurts" and "the largest model wins"** are asserted from the formula.
- **Data**: the requested share of training labels is wrong; test labels never are; the test set is identical across seeds; training and test images do not overlap.
- **Random features**: fixed by their seed, non-negative, neither dead nor always on, full rank at the threshold; enough of them fit wrong labels exactly; test error and weight norm both peak at the threshold; ridge and ensembling lower the peak.
- **Bias-variance**: the two parts sum to the total; variance at the threshold is over ten times larger than on either side.
- **Networks**: a wide one fits noisy labels exactly and a one-unit one cannot; curves are recorded; runs are reproducible.

---

## 10. References

- Belkin, Hsu, Ma, Mandal. *Reconciling Modern Machine-Learning Practice and the Classical Bias-Variance Trade-off.* PNAS, 2019.
- Nakkiran, Kaplun, Bansal, Yang, Barak, Sutskever. *Deep Double Descent: Where Bigger Models and More Data Hurt.* ICLR 2020.
- Belkin, Hsu, Xu. *Two Models of Double Descent for Weak Features.* SIAM Journal on Mathematics of Data Science, 2020. (The formula used here.)
- Hastie, Montanari, Rosset, Tibshirani. *Surprises in High-Dimensional Ridgeless Least Squares Interpolation.* Annals of Statistics, 2022.
- Advani, Saxe, Sompolinsky. *High-Dimensional Dynamics of Generalization Error in Neural Networks.* Neural Networks, 2020.
- Nakkiran, Venkat, Kakade, Ma. *Optimal Regularization Can Mitigate Double Descent.* ICLR 2021.
- Rahimi, Recht. *Random Features for Large-Scale Kernel Machines.* NeurIPS 2007.
- Zhang, Bengio, Hardt, Recht, Vinyals. *Understanding Deep Learning Requires Rethinking Generalization.* ICLR 2017.
- Bartlett, Long, Lugosi, Tsigler. *Benign Overfitting in Linear Regression.* PNAS, 2020.

## Licence

MIT. See [LICENSE](LICENSE).
