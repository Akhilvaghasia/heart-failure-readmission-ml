# Heart Failure 30-Day Readmission Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end classical machine-learning classification project predicting **30-day hospital readmission (`Readmitted_30_Days`)** among heart-failure patients ($N = 12,000$). The project benchmarks **Logistic Regression**, **K-Nearest Neighbors (KNN)**, and a **Decision Tree Classifier**, evaluates performance across clinical classification metrics, diagnoses underfitting and overfitting with empirical evidence, and explores class-imbalance mitigation.

---

## Repository Structure

```text
heart-failure-readmission-ml/
├── data/
│   └── dataset_12000_records.csv          # Heart failure cohort dataset (12,000 rows x 36 cols)
├── notebooks/
│   └── heart_failure_readmission.ipynb    # Executed Jupyter Notebook with code, plots & analysis
├── reports/
│   └── figures/                           # Publication-quality evaluation & diagnostic charts
│       ├── 01_target_distribution.png
│       ├── 02_hyperparameter_tuning.png
│       ├── 03_confusion_matrices.png
│       ├── 04_metric_comparison.png
│       ├── 05_roc_curves.png
│       └── 06_train_vs_test_gap.png
├── src/
│   └── train_and_evaluate.py              # Reproducible standalone training & evaluation script
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/heart-failure-readmission-ml.git
cd heart-failure-readmission-ml

# 2. Create a virtual environment & install dependencies
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Run the end-to-end training & evaluation pipeline
python src/train_and_evaluate.py

# 4. Launch the interactive Jupyter Notebook
jupyter notebook notebooks/heart_failure_readmission.ipynb
```

---

## 1. Dataset, Target & Data Quality Audit

- **Dataset Dimensions:** `12,000` patient records across `36` columns (`1` identifier, `34` clinical/utilization predictors, and `1` binary target).
- **Target Variable (`Readmitted_30_Days`):** Binary integer (`0` = Not readmitted within 30 days: **8,400 patients / 70.0%**; `1` = Readmitted within 30 days: **3,600 patients / 30.0%**).
- **Feature Breakdown:**
  - *Excluded Identifier (1):* `Patient_ID` (`PT_00001`–`PT_12000`) — dropped prior to modeling to prevent non-generalizable memorization.
  - *Categorical Features (4):* `Gender` (Male/Female), `Smoking_Status` (Yes/No), `Alcohol_Consumption` (Yes/No), `Heart_Failure_Type` (HFrEF, HFmrEF, HFpEF) — encoded via `OneHotEncoder(drop='first')` yielding 5 binary indicators.
  - *Numeric & Binary Clinical Features (30):* Demographics (`Age`, `BMI`), lifestyle (`Exercise_Frequency`), comorbidities (`Hypertension`, `Diabetes`, `Chronic_Kidney_Disease`, `Coronary_Artery_Disease`, `Previous_Stroke`, `Atrial_Fibrillation`), prior utilization (`Previous_HF_Admissions`, `Previous_Hospital_Admissions`), severity & vitals (`NYHA_Class`, `Ejection_Fraction`, `Systolic_BP`, `Diastolic_BP`, `Heart_Rate`, `Oxygen_Saturation`), lab biomarkers (`Creatinine`, `Sodium`, `Potassium`, `Hemoglobin`, `Blood_Glucose`, `BNP`), index hospitalization (`Length_of_Stay`, `ICU_Admission`, `Emergency_Admission`), and discharge therapies (`Beta_Blocker`, `ACE_ARB`, `Diuretic`, `SGLT2_Inhibitor`).
- **Data Quality & Leakage Check:**
  - **0 missing values** and **0 duplicate rows**.
  - **Physiological Anomaly:** `150` records (`1.25%`) have `Systolic_BP <= Diastolic_BP`, retained to reflect real-world EHR measurement artifacts rather than introducing synthetic imputation bias.
  - **Zero Post-Discharge Leakage:** All features represent baseline history, inpatient clinical measurements, or discharge prescriptions recorded *at or before discharge*—prior to the 30-day post-discharge follow-up window. *(Operational implication: because `Length_of_Stay` and discharge medications are included, this model is intended for **discharge-planning risk stratification**, not admission-time triage.)*

![Target Distribution](reports/figures/01_target_distribution.png)

---

## 2. Hyperparameter Selection (5-Fold Stratified Cross-Validation)

All preprocessing (`StandardScaler` + `OneHotEncoder`) was encapsulated in a `scikit-learn` `Pipeline` and fitted **exclusively on the training split** (`n = 9,600`, 80%) to prevent data leakage into the validation folds or held-out test set (`n = 2,400`, 20%).

| Model | Hyperparameter Sweep (5-Fold CV on Training Set) | Selected Setting | Selection Rationale |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | `C` $\in \{0.001, 0.01, 0.1, 1.0, 10, 100\}$ | `C=1.0`, `penalty='l2'`, `solver='lbfgs'` | CV ROC-AUC plateaus at **0.9521** and CV F1 at **0.8130** for $C \ge 0.1$; $C=1.0$ balances bias and L2 shrinkage cleanly. |
| **K-Nearest Neighbors** | $k \in \{1, 3, 5, 7, 11, 15, 21, 31, 45\}$ | `n_neighbors=15`, Euclidean ($p=2$) | Small $k$ ($k=3$) overfits (`Train Acc = 0.9106`, `CV AUC = 0.8506`); $k=15$ achieves peak CV F1 (**0.6998**) with strong CV AUC (**0.9144**). |
| **Decision Tree** | `max_depth` $\in \{3, 5, 7, 10, 	ext{None}\}$, `min_samples_leaf` $\in \{1, 10, 25\}$ | `max_depth=7`, `min_samples_split=50`, `min_samples_leaf=25` | Unpruned trees (`depth=None, leaf=1`) memorize training data (`Train Acc = 1.0000`, `CV AUC = 0.7604`); `depth=7, leaf=25` maximizes CV ROC-AUC (**0.8933**) while bounding variance. |

![Hyperparameter Tuning](reports/figures/02_hyperparameter_tuning.png)

---

## 3. Mandatory Model Comparison Table & Verdict

Evaluated on the identical stratified held-out test set ($n = 2,400$: `1,680` non-readmitted, `720` readmitted):

| Model | Train Acc. | Test Acc. | Precision | Recall | F1 | ROC-AUC | Fit diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **0.8945** | **0.8950** | 0.8524 | **0.7861** | **0.8179** | **0.9562** | **Optimal Generalization** (Train–Test gap: `-0.05%`) |
| **KNN ($k=15$)** | 0.8645 | 0.8488 | **0.8711** | 0.5819 | 0.6978 | 0.9170 | **Mild Overfitting & High-Dimensionality Recall Loss** (`+1.57%` gap) |
| **Decision Tree (`depth=7, leaf=25`)** | 0.8697 | 0.8467 | 0.7675 | 0.7014 | 0.7329 | 0.9021 | **Moderate Overfitting** (`+2.30%` gap; controlled vs. `+21.00%` unpruned) |

### Confusion Matrices (Test Set, $n = 2,400$)

| Model | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 1,582 (`65.9%`) | 98 (`4.1%`) | 154 (`6.4%`) | 566 (`23.6%`) |
| **KNN ($k=15$)** | 1,618 (`67.4%`) | 62 (`2.6%`) | 301 (`12.5%`) | 419 (`17.5%`) |
| **Decision Tree (`depth=7, leaf=25`)** | 1,527 (`63.6%`) | 153 (`6.4%`) | 215 (`9.0%`) | 505 (`21.0%`) |

- **True Positive (TP):** High-risk patient correctly flagged for transitional care and actually readmitted within 30 days.
- **True Negative (TN):** Low-risk patient correctly cleared for routine discharge and not readmitted.
- **False Positive (FP):** Patient flagged as high risk who would not have been readmitted (triggers unnecessary follow-up phone calls or nurse visits—low clinical harm, moderate resource cost).
- **False Negative (FN):** High-risk patient falsely cleared as low risk who is subsequently readmitted within 30 days (missed opportunity for intervention—high clinical morbidity and hospital penalty risk).

![Confusion Matrices](reports/figures/03_confusion_matrices.png)

### Evidence-Based Model Selection Verdict
**Logistic Regression** is unambiguously the best model for clinical deployment:
1. **Superior Discrimination & Calibration:** Achieves the highest **ROC-AUC (0.9562)**, **F1-Score (0.8179)**, **Recall (0.7861)**, and **Test Accuracy (0.8950)**.
2. **Lowest Clinical Miss Rate:** Captures **566 of 720** actual readmissions (`78.6%`), missing **147 fewer high-risk patients** than KNN (`419/720`, `58.2%` Recall) and **61 fewer** than the Decision Tree (`505/720`, `70.1%` Recall).
3. **Zero Generalization Gap:** Train accuracy (`89.45%`) and test accuracy (`89.50%`) are virtually identical (`-0.05%` difference), proving that additive log-odds risk factors (prior admissions, CKD, BNP, ejection fraction, length of stay) align naturally with a regularized linear boundary.
4. **Clinical Interpretability:** Produces transparent odds ratios for every risk factor and well-calibrated probabilities that clinicians can threshold according to care-team capacity.

| Metric Comparison | ROC Curves | Train vs. Test Generalization Gap |
| :---: | :---: | :---: |
| ![Metrics](reports/figures/04_metric_comparison.png) | ![ROC](reports/figures/05_roc_curves.png) | ![Gap](reports/figures/06_train_vs_test_gap.png) |

---

## 4. Core Analytical Questions (Q1–Q14)

### Q1. Target Class Distribution & Why Balance Matters
`Readmitted_30_Days` has **8,400 negatives (70.0%)** and **3,600 positives (30.0%)**—a moderately imbalanced **2.33 : 1** ratio. A naive dummy classifier predicting `0` for every patient achieves **70.0% accuracy** while failing to detect a single readmission (`0.0%` Recall). Furthermore, standard classifiers optimizing overall accuracy naturally bias decision boundaries toward the 70% majority class, depressing sensitivity on the clinically critical 30% readmission class.

### Q2. Preprocessing Steps & Leakage Prevention
1. **Excluded `Patient_ID`:** Removed before splitting because unique IDs carry zero predictive signal.
2. **Stratified 80/20 Train–Test Split (`random_state=42`):** Executed *first* so test statistics never influence scaling or encoding parameters.
3. **Standardization (`StandardScaler`):** Fitted on `X_train` only (`z = (x - mu_train) / sigma_train`) and applied to `X_test` across all 30 numeric variables so features like `BNP` (`50–4,097`) do not dominate features like `Potassium` (`2.8–6.4`).
4. **One-Hot Encoding (`OneHotEncoder(drop='first')`):** Fitted on `X_train` only to convert nominal strings (`Gender`, `Smoking_Status`, `Alcohol_Consumption`, `Heart_Failure_Type`) into numeric columns without imposing false ordinality.

### Q3. Why Feature Scaling Is Critical for KNN vs. Less Critical for Logistic Regression
- **KNN** classifies points using Euclidean distance $d(\mathbf{x}, \mathbf{x}') = \sqrt{\sum_j (x_j - x'_j)^2}$. Without scaling, `BNP` (variance $pprox 41,500$) contributes over $100,000	imes$ more to squared distance than `Potassium` (variance $pprox 0.28$), rendering clinical electrolytes and binary comorbidities invisible to neighbor lookups.
- **Logistic Regression** learns separate weights $w_j$ per feature ($z = \mathbf{w}^T\mathbf{x} + b$), so unregularized coefficients can rescale automatically to absorb unit differences. Scaling still matters in regularized Logistic Regression because the L2 penalty $\lambda \sum w_j^2$ penalizes all weights equally—without scaling, small-scale features require larger $w_j$ and are unfairly over-penalized, and gradient-based solvers (`lbfgs`) converge slower on ill-conditioned Hessians.

### Q4. Selection of $k$ in KNN & Bias–Variance Trade-off
Using 5-fold stratified cross-validation on the training set (`k` $\in \{1, 3, 5, 7, 11, 15, 21, 31, 45\}$), **`k = 15`** was selected because it achieved the highest CV F1-score (`0.6998`) alongside strong CV ROC-AUC (`0.9144`).
- **When $k$ is too small (e.g., $k=1$ or $k=3$):** Decision boundaries become jagged and sensitive to individual noisy training patients (`k=3` reaches `91.06%` train accuracy vs. `83.87%` test accuracy—a `7.19%` overfitting gap).
- **When $k$ is too large (e.g., $k=45$):** Neighborhoods span overly broad regions of the 35-dimensional feature space; because 70% of patients belong to class `0`, large neighborhoods increasingly vote for the majority class, causing **underfitting** of the minority class (CV F1 drops from `0.6998` at $k=15$ to `0.6720` at $k=45$).

### Q5. Decision Tree Settings & Generalization Control
We configured **`max_depth=7`**, **`min_samples_split=50`**, and **`min_samples_leaf=25`**.
- **Unconstrained trees (`max_depth=None, min_samples_leaf=1`)** partition data until leaves are pure, memorizing training noise (`Train Acc = 100.00%`, `Test Acc = 79.00%`, a massive **`21.00%`** overfitting gap).
- **Capping `max_depth=7`** limits interaction order to at most 7 sequential splits, while **`min_samples_leaf=25`** guarantees every terminal prediction averages at least 25 patients, smoothing leaf probabilities and boosting test ROC-AUC from `0.7504` (unpruned) to **`0.9021`**.

### Q6. Comprehensive Multi-Metric Comparison & Best Model
Across all five metrics on the test set:
- **Logistic Regression** leads in **ROC-AUC (`0.9562`)**, **F1 (`0.8179`)**, **Recall (`0.7861`)**, and **Accuracy (`0.8950`)**, with strong **Precision (`0.8524`)**.
- **KNN ($k=15$)** achieves the highest **Precision (`0.8711`)** because it only predicts readmission when a dense cluster of neighbors agrees, but suffers severe **Recall collapse (`0.5819`)** in 35 dimensions.
- **Decision Tree (`depth=7, leaf=25`)** provides moderate **Recall (`0.7014`)** and **F1 (`0.7329`)**, outperforming KNN on sensitivity but trailing Logistic Regression across every metric due to axis-aligned step-function approximations of smooth risk gradients.

### Q7. Most Important Metric in a Healthcare Readmission Setting
In 30-day heart-failure readmission screening, **Recall (Sensitivity)**—paired with **PR-AUC / F1-Score** to guard against alert fatigue—deserves primary attention:
- **Cost of a False Negative (Missed Readmission):** A discharged high-risk patient receives no transitional care, risking acute decompensation, emergency re-hospitalization, mortality, and CMS/payer readmission penalties.
- **Cost of a False Positive (False Alarm):** A low-risk patient receives an extra follow-up phone call, telemonitoring check-in, or early outpatient clinic visit—interventions that are non-invasive, low-cost, and clinically benign. Because FNs carry far heavier clinical and financial consequences than FPs, high Recall is paramount, provided Precision remains high enough (`~75–85%`) not to overwhelm nursing staff.

### Q8. Overfitting Diagnosis (With Quantitative Evidence)
- **Unpruned Decision Tree (`depth=None, leaf=1`) — Severe Overfitting:** Achieves **`1.0000` (`100.0%`)** training accuracy vs. **`0.7900` (`79.0%`)** test accuracy—a **`+21.00%`** generalization gap.
- **Tuned Decision Tree (`depth=7, leaf=25`) — Moderate Overfitting:** Achieves **`0.8697`** train accuracy vs. **`0.8467`** test accuracy (**`+2.30%`** gap), showing that residual variance remains even after pre-pruning.
- **KNN (`k=15`) — Mild Overfitting:** Achieves **`0.8645`** train accuracy vs. **`0.8488`** test accuracy (**`+1.57%`** gap), reduced substantially from `+7.19%` at `k=3`.
- **Logistic Regression — No Overfitting:** Achieves **`0.8945`** train accuracy vs. **`0.8950`** test accuracy (**`-0.05%`** gap).

### Q9. Underfitting Diagnosis (With Quantitative Evidence)
None of the three *selected* models underfit, as all exceed the `70.0%` majority-class baseline by `14.7–19.5` percentage points and achieve test ROC-AUC $> 0.90$. However, our hyperparameter experiments demonstrated **clear underfitting** when capacity was overly constrained:
- **Shallow Decision Tree (`max_depth=2` or `3`):** Train accuracy stalls at `0.8016` (`depth=2`) and `0.8267` (`depth=3`) with CV ROC-AUC of `0.8510`, unable to capture multi-factor clinical interactions.
- **Heavily Regularized Logistic Regression (`C=0.001`):** Over-shrinks coefficients toward zero, dropping CV F1 from `0.8134` down to `0.7632`.

### Q10. Three Practical Ways to Reduce Overfitting
1. **Cost-Complexity Post-Pruning (`ccp_alpha`) & Stricter Leaf Constraints:** Pruning weak subtrees in the Decision Tree using `ccp_alpha` selected via CV removes splits driven by localized training noise.
2. **Dimensionality Reduction / Feature Selection (e.g., L1 Lasso or Permutation Importance):** Removing low-signal features (`BMI`, `Diastolic_BP`, `Previous_Stroke`) reduces Euclidean distance dilution in KNN and prevents spurious splits in Decision Trees.
3. **Ensemble Variance Reduction (Random Forest / Bagging):** Averaging hundreds of decorrelated trees trained on bootstrap samples cancels out individual tree variance while preserving non-linear interactions.

### Q11. Three Practical Ways to Fix Underfitting
1. **Increase Model Capacity / Relax Regularization:** Increase `max_depth` (e.g., from `3` to `7`) in Decision Trees or increase `C` (reduce L2 penalty $\lambda = 1/C$) in Logistic Regression so decision boundaries can fit true clinical risk gradients.
2. **Domain-Specific Feature Engineering:** Create clinically meaningful composite features such as **Pulse Pressure** (`Systolic_BP - Diastolic_BP`), **HF-to-Total Admission Ratio** (`Previous_HF_Admissions / (Previous_Hospital_Admissions + 1)`), and **Guideline-Directed Medical Therapy (GDMT) Score** (sum of `Beta_Blocker`, `ACE_ARB`, `SGLT2_Inhibitor`) to help linear and shallow models capture domain interactions.
3. **Upgrade to Non-Linear Model Families:** Use Gradient Boosted Decision Trees (XGBoost / LightGBM) or RBF-kernel SVMs when linear boundaries cannot separate complex patient subgroups.

### Q12. Is the Highest-Accuracy Model Always the Best Model?
**No.** On a dataset with 70% non-readmissions, a trivial rule predicting `0` for everyone scores **70.0% accuracy** with **0.0% Recall**. More subtly, even among trained models, `KNN (k=15)` edges out `Decision Tree (depth=7)` on Test Accuracy (`0.8488` vs. `0.8467`), yet KNN misses **41.8% of readmitted patients** (`Recall = 0.5819`, `F1 = 0.6978`) whereas the Decision Tree catches **70.1%** (`Recall = 0.7014`, `F1 = 0.7329`). Accuracy treats False Positives and False Negatives as equally costly, which violates clinical risk management.

### Q13. Choosing Between Two Models with Similar ROC-AUC but Different Precision and Recall
If two models achieve comparable ROC-AUC (meaning similar overall ranking ability across thresholds), **choose the model with higher Recall** (or tune the classification threshold $	au < 0.50$ on the better-calibrated model) for 30-day readmission prevention. In hospital discharge workflows, missing an impending readmission (`FN`) risks patient morbidity and financial penalties, whereas extra nurse outreach (`FP`) is inexpensive. Only if care-team bandwidth is strictly capped (e.g., only 50 nurse visits per week) would higher Precision be prioritized to maximize yield per intervention.

### Q14. Limitations & Risks Before Real-World Hospital Deployment
1. **Synthetic / Idealized Data Artifacts:** The dataset has 0% missingness and 1.25% inverted blood pressures (`Systolic_BP <= Diastolic_BP`). Real hospital EHR feeds suffer from missing labs, delayed coding, and heterogeneous measurement units.
2. **Absence of Social Determinants & Outpatient Follow-up Data:** Critical drivers of 30-day readmission—such as medication affordability, caregiver support, transportation access, cognitive status, and scheduled 7-day cardiology appointments—are absent.
3. **Temporal & Population Distribution Shift:** A static model trained on retrospective records can degrade as treatment guidelines evolve (e.g., broader SGLT2i/ARNI adoption) or when deployed across hospitals with different patient demographics, requiring prospective silent-mode validation, subgroup fairness audits, and ongoing calibration monitoring.

---

## 5. Extension Challenge: Class Imbalance Mitigation

To test whether accounting for the 70%/30% class imbalance improves clinical sensitivity, we trained cost-sensitive variants using `class_weight='balanced'`:

| Model Variant | Test Acc. | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Default) | 0.8950 | 0.8524 | 0.7861 | **0.8179** | **0.9562** |
| **Logistic Regression (`class_weight='balanced'`)** | 0.8812 | 0.7649 | **0.8722** (`+8.61%`) | 0.8151 | 0.9560 |
| Decision Tree (Default) | 0.8467 | 0.7675 | 0.7014 | 0.7329 | 0.9021 |
| **Decision Tree (`class_weight='balanced'`)** | 0.8242 | 0.6717 | **0.8097** (`+10.83%`) | **0.7343** | 0.9019 |

**Takeaway:** Applying `class_weight='balanced'` boosts Logistic Regression's Recall from **78.61% to 87.22%** (identifying **62 additional high-risk patients** out of 720 in the test set) while maintaining virtually identical F1 (`0.8151` vs. `0.8179`) and ROC-AUC (`0.9560`). For a hospital prioritizing early intervention over minimizing outreach calls, `Logistic Regression (Balanced)` offers a superior clinical operating point.
