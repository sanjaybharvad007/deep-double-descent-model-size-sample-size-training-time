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
