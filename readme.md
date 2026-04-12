# Salary Prediction with Semi-Supervised Learning

## Abstract

This project implements a semi-supervised learning approach to predict individual income levels (**High vs. Low**) using the **ASEC 2017 (Annual Social and Economic Supplement)** dataset from the U.S. Census Bureau.

The core objective is to leverage a large pool of **unlabeled data (65% of the dataset)** to improve the performance of a model trained on a limited set of **labeled samples (15%)**.

The implementation compares two supervised baselines—**Logistic Regression** and **Random Forest**—against a **Pseudo-Labeling (Self-Training)** strategy. To ensure statistical robustness, the entire pipeline is evaluated across three different random seeds, reporting the **mean** and **variance** of performance metrics.

---

## Dataset and Preprocessing

* **Source:** ASEC 2017 Research File (`pppub17.csv`)

* **Target Variable:** Total Person Income Recode (`PTOT_R`)

  * **High Income:** ≥ $50,000
  * **Low Income:** < $50,000

* **Features:**
  9 key demographic and labor variables including:

  * Age
  * Education Level
  * Sex
  * Race
  * Weeks Worked

* **Data Cleaning & Processing:**

  * Handling of "Not in Universe" (NIU) values
  * Scaling continuous variables using `StandardScaler`
  * One-Hot Encoding for categorical features

---

## Methodology

### 1. Supervised Baselines

Two models are trained using only the labeled portion of the training data:

* **Logistic Regression**

  * Linear baseline for comparison

* **Random Forest**

  * Non-linear model capturing complex feature interactions

---

### 2. Semi-Supervised Learning: Pseudo-Labeling

1. Train a **Random Forest classifier** on the labeled dataset
2. Predict probabilities for unlabeled data
3. Select samples with prediction confidence ≥ **0.85**
4. Assign pseudo-labels to selected samples
5. Retrain the model using:

   * Original labeled data
   * High-confidence pseudo-labeled data

---

### 3. Experimental Design

To ensure robustness against randomness in data splits and model initialization:

* Experiments are run with seeds:

  * `42`
  * `123`
  * `2026`

* Metrics reported:

  * **Mean Accuracy**
  * **Variance**
  * **Standard Deviation**

---

## Reproducibility and Setup

This project uses **Poetry** for dependency management to ensure a consistent environment.

### Environment Requirements

* **Python:** ≥ 3.12
* **Core Dependencies:**

  * scikit-learn
  * pandas
  * numpy
  * matplotlib
  * seaborn
  * scipy
  * ipykernel

---

## Installation

1. **Clone the repository**
   git clone <https://github.com/vydibot/challenge2-5->
   cd challenge2-5-

2. **Create and activate a virtual environment (recommended)**
   ```bash
   cd ./challenge2-5-
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install poetry
   poetry install
   ```

3. **Run the notebook**
   * Open `SSLModel.ipynb` in VS Code / JupyterLab / Jupyter Notebook
   
---

## Results Summary

The final notebook cell generates a statistical summary table comparing:

* Logistic Regression (baseline)
* Random Forest (baseline)
* Semi-Supervised Random Forest

Metrics analyzed:

* Mean Accuracy
* Variance

This comparison helps determine whether the semi-supervised approach:

* Successfully leveraged unlabeled data
* Or suffered from **confirmation bias** due to incorrect pseudo-labels

---

## Notes

* The performance of pseudo-labeling heavily depends on the **confidence threshold** and **initial model quality**.
* Careful evaluation is required to ensure improvements are not due to overfitting or noisy labels.
