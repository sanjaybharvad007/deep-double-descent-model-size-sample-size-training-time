# Experiment log

## 1. First try

- Linear, 40 samples: simulation against formula at 10 / 30 / 45 / 60 / 120 / 200 features: 1.42 / 3.98 / 9.68 / 2.54 / 1.16 / 0.92 against 1.41 / 4.12 / 9.65 / 2.58 / 1.15 / 0.93.
- Random features, 300 images: test error peaked at **400** features (74%), not 300 (57%).
- Networks, widths 2 to 512 with 15% wrong labels: 83, 50, 42, 31, 28, 20%. Monotone.

## 2. The peak in the wrong place

Rank of the 300 × 300 feature matrix: far below 300. Inputs were scaled to [−0.3, 0.7], so `Wx` was small against the bias `b`: features with `b < 0` were always zero and those with `b > 0` were linear in `x`. Standardised the inputs. Rank 294 at 300 features, 300 at 600. Peak now at 300 (79%).
