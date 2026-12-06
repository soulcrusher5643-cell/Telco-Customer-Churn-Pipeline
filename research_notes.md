# Research Notes — Telecom Customer Churn Retention & Offer Targeting

This document records the technical and business modeling concepts researched while building the Telecom Customer Churn Retention & Offer Targeting system.

---

## 1. Handling Blank `TotalCharges` Values & Zero-Tenure Customers

### What did you need to understand?
In the IBM/Kaggle Telco Customer Churn schema (`WA_Fn-UseC_-Telco-Customer-Churn.csv`), `TotalCharges` is stored as text because newly onboarded customers with `tenure == 0` often contain whitespace-only strings (`" "`) rather than `"0"` or `NaN`. We needed to understand how to parse and impute these values without silently dropping valid new customers or causing division-by-zero errors in downstream ratio features.

### What did you research?
- Pandas string-to-numeric coercion (`pd.to_numeric(..., errors="coerce")`) and whitespace handling across `object` and pandas 3.0 `string` dtypes.
- Domain semantics of zero-tenure billing records in subscription telecom datasets.
- Safe ratio computation using `Series.clip(lower=1)` when deriving average monthly billing (`TotalCharges / tenure`).

### What did you learn?
- Simply running `astype(float)` raises a `ValueError` on `" "`, whereas `pd.to_numeric(..., errors="coerce")` converts non-numeric or blank strings into `NaN` predictably.
- Zero-tenure customers are newly acquired subscribers who have not yet completed a full billing cycle; dropping them removes valuable early-lifecycle signal, whereas global median imputation assigns unrealistically large cumulative charges (e.g., `$1,400+`) to a `tenure = 0` account.
- Setting `TotalCharges = 0.0` when `tenure == 0` (and `tenure * MonthlyCharges` for any rare positive-tenure missing row) preserves domain consistency and avoids train/test leakage.

### How did you apply it?
In [`src/preprocessing.py`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/preprocessing.py), [`clean_churn_data`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/preprocessing.py) strips whitespace across all string/object columns, coerces `TotalCharges` to numeric, imputes missing values with `0.0` where `tenure == 0` and `tenure * MonthlyCharges` where `tenure > 0`, and normalizes `tenure` and `MonthlyCharges` as non-negative numeric columns. In [`src/features.py`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/features.py), `avg_billed_monthly` divides `TotalCharges` by `tenure.clip(lower=1)`.

### Why did you choose that approach?
Domain-aware deterministic imputation preserves 100% of rows, requires no dataset-level statistics (zero leakage), keeps `TotalCharges` physically consistent with `tenure` and `MonthlyCharges`, and prevents division-by-zero errors in engineered features.

---

## 2. Preventing Data Leakage with `ColumnTransformer` & `Pipeline`

### What did you need to understand?
How to scale numeric variables (`StandardScaler`) and one-hot encode categorical variables (`OneHotEncoder`) across mixed telecom features without leaking held-out test set distributions or category frequencies into training.

### What did you research?
- Scikit-learn `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- Interaction between sparse one-hot outputs and gradient-boosted histogram trees (`HistGradientBoostingClassifier`).
- Why `fit_transform` on the full dataset prior to `train_test_split` leaks test mean/variance and inflates cross-validation/test estimates.

### What did you learn?
- Wrapping imputation, scaling, and encoding inside a `ColumnTransformer` inside a scikit-learn `Pipeline` guarantees that `.fit()` learns medians, means, standard deviations, modes, and category vocabularies exclusively from the training fold during both `cross_val_score` and final `train_test_split` evaluation.
- `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` handles unseen categories safely at inference time and outputs dense arrays compatible with both `LogisticRegression` and `HistGradientBoostingClassifier`.
- Keeping statistical scaling inside `ColumnTransformer` (while keeping `clean_churn_data` focused on type/range normalization in real dollar/month units) preserves raw `MonthlyCharges` for downstream financial calculations (`monthly_revenue_at_risk` and `high_value_monthly_charge`).

### How did you apply it?
[`build_preprocessor`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/modeling.py) constructs separate numeric (`SimpleImputer("median")` + `StandardScaler()`) and categorical (`SimpleImputer("most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`) sub-pipelines. [`train_and_compare_models`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/modeling.py) splits the data first and builds a fresh `Pipeline` for each candidate model.

### Why did you choose that approach?
It makes leakage structurally impossible across both cross-validation and held-out testing, keeps business units intact during feature engineering and decision scoring, and ensures reproducible inference on new batches.

---

## 3. Stratified Splitting & Imbalanced Model Selection

### What did you need to understand?
Telecom churn is moderately imbalanced (~26–27% positive class). We needed to ensure both train/test splits and cross-validation folds preserve class proportions, and choose comparison models and metrics aligned with retention ranking rather than raw accuracy alone.

### What did you research?
- `train_test_split(..., stratify=target)` and `StratifiedKFold` cross-validation.
- Linear vs. non-linear tabular baselines: `LogisticRegression(max_iter=1000, class_weight="balanced")` vs. `HistGradientBoostingClassifier`.
- Ranking and threshold metrics: ROC-AUC, PR-AUC (`average_precision_score`), F1-score, Precision, Recall, and Confusion Matrix.

### What did you learn?
- Stratified splitting ensures consistent churn base rates in training and test cohorts, stabilizing ROC-AUC and PR-AUC comparisons.
- `LogisticRegression(..., class_weight="balanced")` provides a strong, interpretable linear baseline that upweights minority churners, while `HistGradientBoostingClassifier` captures non-linear interactions (e.g., short tenure combined with Fiber optic service and Month-to-month contracts).
- ROC-AUC evaluates ranking quality across all operating thresholds—critical when retention teams prioritize customers from highest to lowest probability under budget constraints—while PR-AUC, Recall, and F1 reveal minority-class capture at fixed thresholds.

### How did you apply it?
[`train_and_compare_models`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/modeling.py) performs an 80/20 stratified split (`test_size=0.2`, `random_state=42`), computes 5-fold stratified CV ROC-AUC on the training split, evaluates both models on the held-out test split, logs all metrics and confusion matrices, and selects the champion model by test ROC-AUC.

### Why did you choose that approach?
Comparing a balanced linear baseline against a gradient-boosted tree model on an identical stratified split prevents overfitting to accuracy and anchors champion selection in ranking performance (ROC-AUC) directly aligned with top-N retention outreach.

---

## 4. Business Risk-Value Tiering & Revenue at Risk

### What did you need to understand?
A churn probability alone is insufficient for commercial retention targeting: saving a `$20/month` customer has a different financial impact than saving a `$105/month` customer. We needed a transparent decision layer that translates model probabilities into actionable retention offers and expected financial exposure.

### What did you research?
- Expected value / revenue-at-risk framing: `monthly_revenue_at_risk = churn_probability * MonthlyCharges`.
- Two-dimensional risk-by-value segmentation matrices using configurable probability thresholds (`high_risk_threshold = 0.60`, `medium_risk_threshold = 0.35`) and revenue thresholds (`high_value_monthly_charge = 70.0`).

### What did you learn?
- High-touch retention offers (dedicated account outreach or custom discounts) are margin-destructive if applied indiscriminately to low-ARPU or low-risk subscribers.
- Segmenting by both churn risk and monthly revenue lets retention operations allocate human outreach to high-risk, high-value accounts (`>= 60%` probability and `>= $70/month`), automated plan checks/discounts to high-risk standard-value accounts, low-cost bundle/auto-pay nudges to medium-risk accounts (`35%–60%`), and passive monitoring to low-risk accounts (`< 35%`).

### How did you apply it?
In [`src/decision.py`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/decision.py), [`assign_retention_actions`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/decision.py) maps every scored customer to one of four standardized retention actions, calculates `monthly_revenue_at_risk`, labels `risk_tier` and `value_tier`, and sorts descending by `churn_probability`.

### Why did you choose that approach?
Keeping decision rules explicit and parameterized inside frozen [`PipelineConfig`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/config/settings.py) makes commercial policy transparent, unit-testable, and easy to tune when retention budgets or offer costs change.

---

## 5. Domain Feature Engineering (`tenure_bucket`, `avg_billed_monthly`, `addon_count`)

### What did you need to understand?
Whether raw demographic and billing columns can be enriched with interpretable telecom lifecycle and product-stickiness signals without introducing target leakage.

### What did you research?
- Customer lifecycle cohorts in subscription businesses (`0-12m`, `13-24m`, `25-48m`, `49m+`).
- Product stickiness / switching-cost proxies (count of subscribed add-on services).
- Billing consistency ratios comparing historical realized spend (`TotalCharges / max(tenure, 1)`) against current `MonthlyCharges`.

### What did you learn?
- Early-tenure cohorts (`0-12m`) exhibit disproportionately higher churn than multi-year cohorts (`49m+`), and binning helps linear baselines capture non-linear tenure decay.
- Customers bundled with multiple add-ons (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) face higher switching friction.
- All three features depend strictly on per-customer attributes available at prediction time, guaranteeing zero target leakage.

### How did you apply it?
[`add_business_features`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/features.py) computes `tenure_bucket`, `avg_billed_monthly`, and `addon_count` deterministically on the cleaned DataFrame prior to train/test splitting.

### Why did you choose that approach?
These features are simple, domain-grounded, interpretable in executive reporting, and safe for both linear and tree-based models.
