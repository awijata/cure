# CURE: Adaptive Multi-Channel Fusion via Genetic Optimization for Chronic Wound Image Analysis

Code for the paper "CURE: Adaptive Multi-Channel Fusion via Genetic Optimization for Chronic Wound Image Analysis" by Agata M. Wijata and Maria Bieńkowska, published at the Genetic and Evolutionary Computation Conference (GECCO '26), July 13–17, 2026, San José, Costa Rica.

We detect chronic wounds in registered color (RGB) and thermal images at the superpixel level. The experiments use 79 scenes from 46 patients of the WoundsDB database, divided into ten folds at the patient level. Since the Simple Linear Iterative Clustering (SLIC) algorithm weights all channels equally, we optimize four channel weights (L, a, b, temperature T) and the compactness m for each image, and we derive one consensus vector from the per-image optima. The superpixels are then described by their mean channel values and classified as wound or background by thirteen classifiers, with the decision thresholds and the statistical tests described in "Notes on the protocol".

## What the code computes

- Per-image optimization of `[wL, wA, wB, wT, m]` with six optimizers (Differential Evolution, DE; Particle Swarm Optimization, PSO; CMA-ES; Dual Annealing, DA; Nelder-Mead, NM; NSGA-II) and the default SLIC setting as a baseline.
- The Friedman test, mean ranks, and the critical difference for the undersegmentation error (UE).
- UE of fold-wise consensus weights on held-out folds, compared with the per-image optima (Wilcoxon signed-rank test).
- The final consensus vector `[wL, wA, wB, wT, m]`.
- Superpixel features for the consensus and the default weights, and under-sampling of the background superpixels.
- Ten-fold classification with thirteen classifiers and the metrics accuracy (ACC), sensitivity (SEN), specificity (SPE), F-score (F1), and Matthews correlation coefficient (MCC).
- Fisher's exact test and the Φ coefficient for the predictions of each classifier.

![Distribution of the undersegmentation error for the six optimizers and the default SLIC setting](docs/ue_distribution.png)

Distribution of UE over 158 samples for the six optimizers and the default SLIC setting (None), drawn by `stage0b.ipynb` (Fig. 2 of the paper).

## Installation

```bash
git clone git@github.com:awijata/cure.git
cd cure
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The experiments were run with Python 3.13 on an Apple M3 processor with 16 GB of RAM. `requirements.txt` lists the packages without versions, as the versions used for the paper were not recorded. `xgboost` is optional (`stage2.ipynb` skips XGBoost when it is not installed).

## Data

The images come from WoundsDB (https://chronicwounddatabase.eu/), which has its own terms of use and asks for a citation of the database paper. This repository does not contain the images, the wound masks, the fold assignment (`wound_description_fold.csv`), the superpixel feature tables, or the trained classifiers.

The notebooks expect one folder per case with three files per scene:

```
<CURE_DATA>/
  case_1/
    case_1_1_1_rgb.png    color image
    case_1_1_1_ir.tiff    temperature image
    case_1_1_1_gt.png     wound mask
```

`wound_description_fold.csv` (semicolon-separated, columns `CaseID`, `Fold`, `Path to files`) is read from the repository root.

| Variable | Meaning | Default |
|---|---|---|
| `CURE_DATA` | folder with the case folders | `data/cleaned_patients/` |
| `CURE_MODELS` | folder with the classifiers saved by `stage2.ipynb` | `saved_models/` |
| `CURE_PREDICTIONS` | folder with the per-classifier predictions saved by `stage2.ipynb` | `predictions_details` |

## Quick start

`stage0b.ipynb` needs only `benchmark_results_final_2026.csv`, which is included, and runs in about 5 s:

```bash
jupyter nbconvert --to notebook --execute stage0b.ipynb --output stage0b_run.ipynb
```

It prints the Friedman statistic (Q = 656.28, p = 1.675e-138) and the ranking of Table 2, and it writes `ranking_summary_2026.csv` and `ue_distribution_final.pdf`. There is no test on synthetic data.

## Reproducing the paper

Run the notebooks from the repository root in the order given below. Each notebook reads the files written by the previous ones, and it recomputes everything it writes.

| Notebook | What it computes | Element of the paper | Files written |
|---|---|---|---|
| `stage0a.ipynb` | per-image optimization with six optimizers, two channel normalizations | input of Table 2 and Fig. 2 | `benchmark_results_final_2026.csv`, `fitness_curves_final_2026.csv` |
| `stage0b.ipynb` | Friedman test, mean ranks, critical difference, box plot | Table 2, Fig. 2 | `ranking_summary_2026.csv`, `ue_distribution_final.pdf` |
| `stage0c.ipynb` | UE of fold-wise consensus weights, example segmentations | Table 3, Fig. 3 | `validation_nested_rolling_fold_v2.csv`, `validation_nested_rolling_fold_v2_median.csv`, PNG panels of the selected case |
| `stage0d.ipynb` | final consensus vector | weights used for the features | `final_clinical_weights_v2.csv` |
| `stage1.ipynb` | superpixel features and under-sampling | input of Table 4 | `features_*.csv`, `features_*_BALANCED.csv` |
| `stage2.ipynb` | classification with thirteen classifiers | Table 4 | `all_folds_TEST_results.csv`, `saved_models/`, `predictions_details/` |
| `read_table_summary.ipynb` | M ± SD (Me) of the metrics, Fisher's exact test, Φ coefficient | Table 4 | `table_summary_formatted.csv`, `fisher_test_results.csv` |
| `kolorowanki.ipynb` | prediction overlays for a selected case | Fig. 4 | `inference_results_*/` |

`stage2.ipynb` takes about 3 min on two CPU cores and `read_table_summary.ipynb` about 1 s; the other running times were not measured. The optimizers and four classifiers (DT, RF, RUSBoost, RobustBoost) are not seeded, therefore their numbers change between runs.

The notebooks are the archived state of the code used for the paper, reduced to the cells that correspond to the reported results. The code was edited during the study, so the archived state may differ from the state that produced a given number. The table lists what a rerun of this repository confirmed.

| Reported element | Status of the rerun |
|---|---|
| Table 2, Friedman test, Fig. 2 | identical, from `benchmark_results_final_2026.csv` |
| Table 3, per-image optima (first row) | identical, from `benchmark_results_final_2026.csv` |
| `final_clinical_weights_v2.csv` | identical, from the fold-wise mean DE optima |
| under-sampled feature tables | identical rows, from the feature tables of the paper |
| Table 4, features L, a, b, T | identical for eight classifiers (AdaBoost, GentleBoost, GNB, KNB, KNN, LR, SVM with the linear and the RBF kernel); DT, RF, RUSBoost, RobustBoost, and XGBoost differ by at most 0.02 in the mean ACC and 0.03 in the mean MCC |
| Table 4, features R, G, B, T | not returned by this code state: with `TARGET_FEATURES` set to the R, G, B, T means, the mean ACC of GNB is 0.753 (default weights) and 0.757 (consensus weights), while the paper reports 0.792 and 0.798 |
| per-image optimization, Table 3 (consensus row), feature extraction, Figs. 1, 3, and 4 | not rerun, as they require the images |

Relative to the archived notebooks, cells whose results are not reported (earlier versions of the statistics and feature extraction, classification variants with a fixed threshold of 0.5, the chi-square test) and the box plot of the weight distributions were removed, and hard-coded paths were replaced by the environment variables above. Two further edits were made: the validation with the fold-wise median writes `validation_nested_rolling_fold_v2_median.csv` (it overwrote `validation_nested_rolling_fold_v2.csv` before), and `stage0b.ipynb` prints the Friedman statistic in addition to the p-value.

## Main results

UE of the per-image optimization over 158 samples (79 scenes, two channel normalizations), reported as M ± SD (Me), from `ranking_summary_2026.csv`:

| Method | UE | Mean rank | Group |
|---|---|---|---|
| DE | 0.00286 ± 0.00187 (0.00264) | 2.08 | A |
| NSGA-II | 0.00294 ± 0.00197 (0.00266) | 2.28 | A |
| PSO | 0.00305 ± 0.00197 (0.00280) | 2.88 | B |
| DA | 0.00326 ± 0.00212 (0.00292) | 4.00 | B |
| CMA-ES | 0.00370 ± 0.00208 (0.00340) | 4.46 | B |
| NM | 0.00514 ± 0.00342 (0.00436) | 5.96 | B |
| Default SLIC | 0.00603 ± 0.00419 (0.00531) | 6.35 | B |

With the fold-wise consensus weights, UE amounts to 0.00525 ± 0.00334 (0.00445), which is higher than for the per-image optima (Wilcoxon signed-rank test, p = 3.25e-25) and lower than for the default setting. In the classification with the L, a, b, T features, the MCC of AdaBoost increased from 0.651 ± 0.226 (default weights) to 0.726 ± 0.219 (consensus weights), and the Φ coefficient of its pooled predictions from 0.59 to 0.65.

## Repository layout

```
README.md
LICENSE
requirements.txt
stage0a.ipynb                     per-image optimization, start here
stage0b.ipynb                     statistics of UE
stage0c.ipynb                     validation of the consensus weights
stage0d.ipynb                     final consensus vector
stage1.ipynb                      superpixel features and under-sampling
stage2.ipynb                      classification
read_table_summary.ipynb          result table and statistical tests
kolorowanki.ipynb                 prediction overlays
benchmark_results_final_2026.csv  per-image UE and optimal parameters of every optimizer
ranking_summary_2026.csv          Table 2
final_clinical_weights_v2.csv     consensus vector [wL, wA, wB, wT, m]
docs/ue_distribution.png          figure shown above
```

## Notes on the protocol

- The objective (`objective_function` in `stage0a.ipynb`) sums, over all superpixels, the smaller of the wound and background pixel counts within the superpixel, and divides the sum by the number of image pixels.
- The channels L, a, b, and T are standardized within each image, either with the z-score (`ZScore`) or with the median and interquartile range (`Robust`). Each scene is therefore optimized twice, which gives 158 samples.
- The weights multiply the standardized channels before `skimage.segmentation.slic` is called with `compactness=m` (m is clipped to [0.0001, 0.05]) and `n_segments=int(sqrt(height * width))`.
- The search bounds are wL in [0.1, 1.5], wA and wB in [0.5, 2.5], wT in [1.0, 3.5], and m in [0.001, 0.05]. The default setting is w = 1 and m = 0.01.
- The optimizer budgets differ: DE (population size 10, 20 iterations), PSO (15 particles, 20 iterations), CMA-ES (25 iterations), DA (25 iterations), NM (SciPy defaults), NSGA-II (population 20, 25 generations).
- The critical difference in `stage0b.ipynb` is computed with q = 3.102, k = 7 methods, and N = 158 samples, which gives 0.7539.
- For Table 3, each fold is evaluated with the median of the DE optima of eight other folds (all folds except the evaluated one and the preceding one).
- The vector in `final_clinical_weights_v2.csv` is the median, over the 158 samples, of the fold-wise mean DE optima computed with the same fold scheme (first code cell of `stage0c.ipynb`, then `stage0d.ipynb`).
- The consensus weights in the example segmentation (Fig. 3) are the median of the DE optima of the nine folds that do not contain the selected case.
- A pixel of the mask is treated as wound when its value exceeds 128 (`stage0a.ipynb`, `stage0c.ipynb`, `kolorowanki.ipynb`) or 0 (`stage1.ipynb`). A superpixel is labeled as wound when it contains at least one wound pixel (`stage1.ipynb`).
- Under-sampling keeps all wound superpixels of an image and three times as many randomly selected background superpixels (10 background superpixels for an image without wound superpixels), with seed 42.
- In `stage2.ipynb`, the classifiers are trained on nine folds and tested on the remaining one, and both sets come from the under-sampled tables of the `Robust` normalization. The features (means of L, a, b, and T) are standardized with the statistics of the training folds. The decision threshold of each classifier maximizes the Youden index on the receiver operating characteristic curve of the test fold.
- The metrics are computed for each image of the test fold, and Table 4 reports M ± SD (Me) over the images. Fisher's exact test and the Φ coefficient are computed on the predictions of all folds pooled.
- The classifier names map to scikit-learn and imbalanced-learn as follows: GentleBoost is `AdaBoostClassifier(n_estimators=50)`, RobustBoost is `GradientBoostingClassifier(n_estimators=50)`, and KNB is `BernoulliNB()`.
- In `kolorowanki.ipynb`, the overlay for the optimized weights uses the DE optimum of the selected image, a superpixel is labeled as wound when more than half of its pixels are wound, the features are scaled with `RobustScaler` fitted on the superpixels of the image, and the classifier of the corresponding fold is applied with its default decision rule.
- Where the notation of the paper and this code differ, the code is the reference for the reported numbers.

## Citation and license

```bibtex
@inproceedings{2026_Wijata_CURE,
  author    = {Wijata, Agata M. and Bie{\'n}kowska, Maria},
  title     = {{CURE}: Adaptive Multi-Channel Fusion via Genetic Optimization for Chronic Wound Image Analysis},
  booktitle = {Genetic and Evolutionary Computation Conference (GECCO '26)},
  year      = {2026},
  address   = {San Jos{\'e}, Costa Rica},
  publisher = {ACM},
  doi       = {[DO UZUPEŁNIENIA]}
}
```

The code is released under the MIT license (see `LICENSE`). The WoundsDB data have their own terms of use.
