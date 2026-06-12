# REBAGG: Resampled Bagging for Imbalanced Regression

This repository provides a pure Python implementation of the **REBAGG** ensemble method for imbalanced regression, originally proposed by Branco et al. (2018). 

A major contribution of this repository is the faithful implementation of the continuous utility-based relevance functions and evaluation metrics (`SERA` and `F¹_φ`) originally available only in the R packages `uba` (Ribeiro, 2011) and `IRon` (Ribeiro & Moniz, 2020).

## Key Features
* **Continuous Utility F1-Score (`F¹_φ`)**: Translated line-by-line from the original C/R code of the `uba` package, using a geometric calculation of the error tolerance (`bloss`) and continuous benefit/cost mapping.
* **Relevance Function (`φ`)**: Implemented strictly based on the adjusted Tukey boxplot and cubic Hermite splines with zero-derivative control points, perfectly mirroring `phi.extremes()` from `uba`.
* **Resampling Module (`resreg`)**: A self-contained package to perform Random Oversampling, Undersampling, SMOTER, and WERCS for continuous targets.
* **Reproducibility**: Strong control over random seeds across cross-validation folds.

## Installation

1. Clone this repository:
```bash
git clone https://github.com/cDanx/rebagg-python.git
cd rebagg-python
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Install the local resampling package (`resreg`) in editable mode:
```bash
pip install -e ./resreg
```

## Usage

Place your datasets in the `data/` folder as `.csv` files. The target variable should ideally be named `target` or placed in the last column.

To run the cross-validation pipeline across all datasets:
```bash
python baseline/run_rebagg.py --datasets_dir data --output baseline/results
```