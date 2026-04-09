# Corn Price Direction Prediction

A machine learning project for predicting the next-day price direction (Up/Down) of corn futures using historical commodity and financial market data.

## Project Description

This project applies supervised classification models to predict whether corn futures will close higher or lower the following trading day. Multiple model types are trained and compared, including:

- **Single-layer neural networks** (BFGS optimization via `nnet`)
- **Multi-layer backpropagation neural networks** (via `RSNNS`)
- **Support Vector Machines** — radial, linear, and polynomial kernels (via `caret`/`kernlab`)

Features are derived from several related markets:

| Market | Variables |
|--------|-----------|
| Corn | Close, High, Low, Open, Volume, Returns (T, T-1, T-2), RSI, TP, VRR, Mexp |
| Soybean | Same set |
| Wheat | Same set |
| S&P 500 | Same set |
| EURUSD | Same set |
| Brent Crude | Same set |

The target variable `ClassNextDay` is binary: `Up` (+1) or `Down` (-1).

## Project Structure

```
.
├── data/
│   ├── dataSet.csv        # Raw dataset (semicolon-separated, ~1,400 daily observations)
│   └── dataSet.xls        # Same dataset in Excel format
├── output/                # Cross-validation resample results (CSV) per model
├── plots/
│   └── botxplot.jpg       # Boxplot of normalized feature distributions
├── script.R               # Main pipeline: EDA, preprocessing, model training (10 CV folds)
├── script2.R              # Extended pipeline with 50 CV resamples
└── README.md
```

## Requirements

- **R** >= 4.0
- R packages:
  - [`tidyverse`](https://www.tidyverse.org/) — data manipulation and visualization
  - [`lubridate`](https://lubridate.tidyverse.org/) — date parsing
  - [`caret`](https://topepo.github.io/caret/) — unified model training and cross-validation
  - [`nnet`](https://cran.r-project.org/package=nnet) — single-layer neural networks
  - [`RSNNS`](https://cran.r-project.org/package=RSNNS) — multi-layer neural networks
  - [`kernlab`](https://cran.r-project.org/package=kernlab) — Support Vector Machines

Install all packages from an R console:

```r
install.packages(c("tidyverse", "lubridate", "caret", "nnet", "RSNNS", "kernlab"))
```

## Setup

1. **Clone the repository**

   ```bash
   git clone <repo-url>
   cd corn
   ```

2. **Set the working directory**

   Open `script.R` or `script2.R` and update the `setwd()` call at the top to point to the cloned repository on your machine:

   ```r
   setwd("/path/to/corn")
   ```

3. **Verify the data file**

   Confirm that `data/dataSet.csv` exists. The file uses semicolons as delimiters and commas as decimal separators (European locale).

## Usage

### script.R — Primary pipeline

Runs the full workflow with a time-series cross-validation horizon of 406 observations:

1. Loads and preprocesses `data/dataSet.csv`
2. Performs exploratory correlation analysis
3. Applies min-max normalization using training-set statistics
4. Removes highly correlated variables (EURUSD, High/Low/Open, TP, VRR, Mexp)
5. Trains 11 models using time-slice cross-validation
6. Exports per-model resample results to `output/resamples<ModelName>.csv`
7. Exports per-model predictions to `output/pred<ModelName>.csv`

Run from an R console or RStudio:

```r
source("script.R")
```

### script2.R — Extended pipeline

Identical workflow with a shorter CV horizon (366 observations), producing 50 cross-validation resamples. Results are written to `output/resamples50<ModelName>.csv` and `output/pred50<ModelName>.csv`.

```r
source("script2.R")
```

## Models Trained

| ID | Method | Description |
|----|--------|-------------|
| `BFGSNN` | `nnet` | Single-layer NN, BFGS optimizer, stepwise-selected features |
| `NN1Layer` | `mlpML` | 1-hidden-layer backprop NN |
| `NN2Layer` | `mlpML` | 2-hidden-layer backprop NN |
| `NN3Layer` | `mlpML` | 3-hidden-layer backprop NN |
| `NN1LayerDecay` | `mlpWeightDecayML` | 1-hidden-layer NN with weight decay |
| `NN2LayerDecay` | `mlpWeightDecayML` | 2-hidden-layer NN with weight decay |
| `NN3LayerDecay` | `mlpWeightDecayML` | 3-hidden-layer NN with weight decay |
| `SVMRad` | `svmRadialSigma` | RBF-kernel SVM (auto-tuned sigma) |
| `SVMRadGrid` | `svmRadialSigma` | RBF-kernel SVM (grid-searched C and sigma) |
| `SVMLinear` | `svmLinear` | Linear-kernel SVM |
| `SVMPoly` | `svmPoly` | Polynomial-kernel SVM |

## Cross-Validation Strategy

Time-series cross-validation is used via `caret::createTimeSlices` to prevent data leakage:

- **Initial training window**: 1,000 observations
- **Horizon**: 406 (script.R) / 366 (script2.R) observations
- **Fixed window**: `FALSE` (expanding window)

## Output

After running either script, the `output/` directory will contain CSV files with cross-validation accuracy and Kappa metrics for each model and hyperparameter combination, which can be summarized with the `resamples()` and `summary()` functions in `caret`.
