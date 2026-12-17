# Experiment log

## 1. First try

- Linear, 40 samples: simulation against formula at 10 / 30 / 45 / 60 / 120 / 200 features: 1.42 / 3.98 / 9.68 / 2.54 / 1.16 / 0.92 against 1.41 / 4.12 / 9.65 / 2.58 / 1.15 / 0.93.
- Random features, 300 images: test error peaked at **400** features (74%), not 300 (57%).
- Networks, widths 2 to 512 with 15% wrong labels: 83, 50, 42, 31, 28, 20%. Monotone.

## 2. The peak in the wrong place

Rank of the 300 × 300 feature matrix: far below 300. Inputs were scaled to [−0.3, 0.7], so `Wx` was small against the bias `b`: features with `b < 0` were always zero and those with `b > 0` were linear in `x`. Standardised the inputs. Rank 294 at 300 features, 300 at 600. Peak now at 300 (79%).

## 3. Tests

31 written, 29 passed. Two thresholds were too tight: ridge with penalty 5 at the threshold gives 1.70 (I had asserted under 1.3), and an ensemble of 8 gives 0.70 against 0.82 for one model (I had asserted under 0.8 times).

## 4. First full run

Linear and random-feature results as expected. Networks: no peak with width; over training time a single minimum and then a rise.

## 5. Bias and variance: two mistakes

- Added the decomposition. Bias squared was 0.089, 0.089, 0.091, … 0.087 across all sizes. That is the variance of a one-hot label. The average prediction carried no information: each run had been evaluated on a different test set, because the loader's test split depended on the seed. Fixed the split; added a test.
- Second attempt: bias 6 × 10¹⁷ at 30 features. One near-zero singular value. Added a cut-off of 10⁻⁸ in the pseudo-inverse.

Both changes touch every experiment, so everything was run again.

## 6. Final run

782 seconds (the test suite of another project was running beside it; alone it takes about 510). All numbers in the README are from this run.

## Not done

- Larger networks, convolutional models, more data.
- Non-Gaussian features in the linear theory.
- A penalty chosen without looking at test error.
