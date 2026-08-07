# Responsible AI Credit Governance

> An AI Governance and Monitoring Platform for fintech credit decision systems — built to audit whether a bank's AI model is fair, explainable, and trustworthy.

---

## What This Project Is

Most ML projects stop at accuracy. This project goes further.

Banks use AI to decide who gets loans and who gets rejected. These models learn from historical data — and historical data often contains gender bias, income bias, and unfair patterns. A model trained on that data inherits those patterns and amplifies them at scale, affecting thousands of real people.

This project acts as an **AI auditor**. It takes a trained credit risk model and systematically inspects it for:

- **Fairness** — does it treat all demographic groups equally?
- **Bias** — has it learned discriminatory patterns from history?
- **Explainability** — can we explain every decision in plain language?
- **Drift** — does it stay reliable as the world changes over time?

---

## Dataset

**German Credit Dataset** — 1000 customer records, 9 features, 1 target variable.

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Customer age |
| Sex | Categorical | male / female |
| Job | Ordinal | 0 (unskilled) → 3 (highly skilled) |
| Housing | Categorical | own / rent / free |
| Saving accounts | Categorical | little / moderate / quite rich / rich |
| Checking account | Categorical | little / moderate / rich |
| Credit amount | Numeric | Loan amount in DM |
| Duration | Numeric | Loan duration in months |
| Purpose | Categorical | car / education / business / etc. |
| **Risk** | **Target** | **good / bad** |

---

## Project Architecture

```
responsible-ai-credit-governance/
│
├── data/
│   ├── raw/                    # Original untouched dataset
│   ├── processed/              # Cleaned, encoded, scaled data + train/test splits
│   └── drifted/                # Simulated new-world customer data for drift testing
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_fairness_analysis.ipynb
│   ├── 05_explainability_analysis.ipynb
│   └── 06_drift_detection.ipynb
│
├── models/
│   ├── logistic_regression.pkl
│   ├── xgboost_model.pkl
│   ├── encoders.pkl
│   └── scaler.pkl
│
├── reports/                    # Generated governance outputs and charts
├── src/                        # Modular reusable code (future phase)
└── dashboard/                  # UI layer (future phase)
```

---

## Governance Pipeline

```
Raw Data → Preprocessing → Model Training → Fairness Audit → Explainability Audit → Drift Detection
```

Each stage is a governance checkpoint, not just a technical step.

---

## Notebooks

### 01 — Data Understanding
Explored the raw dataset to understand its structure and detect early bias signals before any model is trained.

Key findings:
- 70/30 class imbalance (good/bad risk) — a lazy model can fake 70% accuracy
- Missing values in `Saving accounts` (18.3%) and `Checking account` (39.4%)
- Gender imbalance: 690 male vs 310 female applicants
- Bad risk rate differs by gender — first signal of historical bias in the data

---

### 02 — Data Preprocessing
Cleaned and transformed the dataset with governance-conscious decisions at every step.

| Step | Decision | Governance Reason |
|---|---|---|
| Missing values | Filled with `'unknown'` | Avoids false financial assumptions about unknown customers |
| Categorical encoding | LabelEncoder + saved encoders | Encoders saved so decisions can be traced back to human-readable labels |
| Scaling | StandardScaler | Prevents high-magnitude features (Credit amount) from dominating |
| Train/test split | 80/20, stratified, random_state=42 | Reproducible and class-balanced evaluation |

---

### 03 — Model Training

Trained two models intentionally to compare accuracy versus trustworthiness — a core governance tension.

| Model | Accuracy | ROC-AUC | Recall (bad) |
|---|---|---|---|
| Logistic Regression | 74.5% | **0.7626** | 90.0% |
| XGBoost | 75.0% | 0.7348 | 85.7% |

**Key insight:** XGBoost has marginally higher accuracy but worse AUC. Logistic Regression separates risk better and is fully explainable — making it the more responsible choice for a production banking system.

![ROC Curves](reports/roc_curves.png)
![Confusion Matrices](reports/confusion_matrices.png)

---

### 04 — Fairness Analysis

Audited both models for discriminatory behavior across sensitive groups using formal fairness metrics.

**Metrics used:**
- **Approval Rate** — percentage of customers approved per group
- **False Positive Rate** — good customers wrongly rejected, per group
- **Disparate Impact Ratio (DIR)** — minority approval rate ÷ majority approval rate. Below 0.80 is legally considered discriminatory.

**Groups analyzed:** Gender (male/female) · Age (young/middle/senior) · Housing (own/rent/free)

![Gender Fairness](reports/gender_fairness.png)

> A fair model should show similar approval rates and DIR ≥ 0.80 across all groups. Any gap becomes a documented governance finding with a recommended corrective action.

---

### 05 — Explainability Analysis (SHAP)

Used SHAP (SHapley Additive exPlanations) to explain why the model makes each individual decision.

**What SHAP does:** Assigns every feature a contribution score for every single prediction. Positive = pushed toward bad risk. Negative = pushed toward good risk. The sum of all SHAP values equals the model's output.

**Why it matters for governance:**
- Regulators (GDPR, RBI guidelines) require explainability in automated lending decisions
- Customers have the right to know why they were rejected
- SHAP reveals whether the model is directly using gender as a decision factor — a direct discrimination signal

![SHAP Summary](reports/shap_summary.png)

**Governance probe:** Measured mean absolute SHAP value for the `Sex` feature directly. High value = model relies on gender to decide. This confirms or clears the bias signals found in Notebook 04.

---

### 06 — Drift Detection *(in progress)*

Simulates new incoming customer data representing changed real-world conditions (recession, inflation, festive loan spikes) and measures whether the model's behavior has shifted significantly. Drift is a signal that the model needs retraining.

---

## Key Governance Concepts

**Bias** — when a model learns unfair historical patterns. Example: if women were historically rejected more, the model learns "female = risky" even if that reflects discrimination, not actual risk.

**Proxy Bias** — indirect discrimination through correlated features. Removing the `Sex` column does not guarantee fairness if `Housing` or `Purpose` encode gender information indirectly.

**Disparate Impact Ratio** — a legal fairness metric. DIR < 0.80 between any two demographic groups is considered evidence of discriminatory impact under lending law in multiple jurisdictions.

**Model Drift** — a model trained on 2020 data may behave incorrectly in 2024 because customer behavior has changed. Continuous monitoring is required.

**Explainability vs Accuracy tradeoff** — a more complex model is not always a better model. In regulated industries, a slightly less accurate but fully explainable model is often the responsible choice.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.12 | Core language |
| Pandas, NumPy | Data manipulation |
| Scikit-learn | Preprocessing, Logistic Regression, metrics |
| XGBoost | Gradient boosting model |
| SHAP | Explainability |
| Matplotlib, Seaborn | Visualization |
| Jupyter Notebooks | Development environment |

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/responsible-ai-credit-governance.git
cd responsible-ai-credit-governance

# Install dependencies
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn jupyter

# Launch notebooks
jupyter notebook notebooks/
```

Run notebooks in order: 01 → 02 → 03 → 04 → 05 → 06

---

## Future Scope

- **Dashboard** — Streamlit UI showing live fairness metrics and SHAP explanations
- **REST API** — FastAPI endpoint that returns a prediction + explanation + fairness flag for any new customer
- **Automated retraining pipeline** — triggered when drift score exceeds threshold
- **Fairness-aware retraining** — reweighing or adversarial debiasing to correct bias at training time

---

## Why This Project Matters

AI in credit scoring is not a research problem — it is a live system affecting millions of loan applications every day. A biased model does not just produce a wrong number; it denies someone a home loan, a business opportunity, or financial stability. Governance platforms like this one are how the industry ensures AI systems remain fair, accountable, and trustworthy over time.

---

*Built as part of a Responsible AI in Fintech learning project.*
