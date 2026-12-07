# Bank Marketing Campaign Optimization & Deposit Conversion Prediction via Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E.svg)](https://scikit-learn.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Statistical%20Testing-8CAAE6.svg)](https://scipy.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Makrufkasr/Bank_Marketing_Campaign_Using_Machine_Learning/blob/main/Bank_Marketing_Campaign_using_Machine_Learning.ipynb)

---

## 1. Problem Statement & Business Context

### Background & Business Problem
A retail bank's direct phone-call marketing campaign for term deposits suffered from suboptimal targeting efficiency: across **11,162** contacted customers, the baseline subscription conversion rate was only **47.4%**. Without predictive lead scoring, telemarketing teams spend significant time and budget contacting low-propensity customers.

To maximize marketing ROI and campaign conversion efficiency, this project combines **statistical hypothesis testing (EDA)** with **supervised Machine Learning classification** to identify high-propensity deposit subscribers prior to outreach.

### Core Business Questions
1. **Predictive Targeting**: Which Machine Learning classifier achieves the highest **Precision** to ensure telemarketing calls focus on customers most likely to subscribe?
2. **Conversion Drivers**: Which demographic, financial, and behavioral factors show statistically significant differences ($\alpha = 0.05$) between subscribers and non-subscribers?
3. **Campaign Execution**: How should target customer personas and outreach schedules be structured to maximize conversion?

### Dataset Scope & Leakage Prevention
- **Source**: [Kaggle Bank Marketing Dataset](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset) (11,162 customer records, 17 raw attributes)
- **Leakage Prevention**: Post-campaign features (`duration` and `poutcome`) and non-actionable channel metadata (`contact`) were removed prior to modeling, leaving **14 pre-campaign features**.
- **Train-Test Split**: **70/30 Stratified Split** (`7,813` training rows / `3,349` test rows) executed *before* Exploratory Data Analysis to prevent data leakage.

---

## 2. Executive Summary & Key Findings

1. **Champion Model Performance (+30.9% Conversion Lift)**:
   - **Tuned Random Forest Classifier** achieved **78.31% Precision** (`0.7831`), **55.51% Recall**, **0.6497 F1-Score**, and **0.7659 ROC-AUC** on the unseen test set.
   - Targeting only model-predicted subscribers lifts campaign conversion efficiency from the **47.4% baseline** to **78.3%** (capturing **892** actual subscribers out of **1,139** predicted positives).
2. **Key Statistical Drivers (Chi-Square & One-Way ANOVA, $\alpha = 0.05$)**:
   - **Age & Life Stage**: Retirees (**60+**) showed the highest conversion propensity (**29.0%** relative conversion share), followed by young professionals (**21–30** at **22.0%**).
   - **Account Balance**: Subscribers hold a **28.9% higher median balance** (**$729** vs **$424** for non-subscribers).
   - **Debt & Credit Profile**: Customers without personal loans or mortgages, and with zero credit default history, convert significantly more often (**60%** vs **40%**).
   - **Campaign Timing & Frequency**: Outreach in **Q1 (Jan–Mar)** and during the **first two weeks of the month (1W–2W)** significantly outperforms later periods; optimal outreach is capped at **1–3 contacts**.

---

## 3. Exploratory Data Analysis & Statistical Validation

![Baseline Conversion Rate](assets/conversion_rate_baseline.png)

### Key Behavioral & Timing Insights

| Analytical Dimension | Statistical Test | Key Finding |
| :--- | :--- | :--- |
| **Age Bracket (`age_cat`)** | Chi-Square ($p < 0.05$) | **60+ (29.0%)** and **21–30 (22.0%)** lead conversion propensity. |
| **Account Balance (`balance`)** | One-Way ANOVA ($p < 0.05$) | Subscribers hold **28.9% higher median balance** ($729 vs $424). |
| **Personal & Mortgage Loans** | Chi-Square ($p < 0.05$) | Zero-loan customers convert significantly higher (**60%** vs **40%**). |
| **Occupation (`job`)** | Chi-Square ($p < 0.05$) | **Retired (19%)** and **Management (15%)** outperform blue-collar (**11%**). |
| **Marital Status (`marital`)** | Chi-Square ($p < 0.05$) | **Single (37%)** converts higher than divorced (**32%**) and married (**30%**). |
| **Campaign Timing (`quarter`, `week`)** | Chi-Square ($p < 0.05$) | **Q1 (Jan–Mar)** and **Weeks 1–2** generate peak conversion rates. |

<p align="center">
  <img src="assets/age_group_conversion.png" width="48%" alt="Age Group Conversion" />
  <img src="assets/quarter_conversion.png" width="48%" alt="Quarterly Conversion" />
</p>

<p align="center">
  <img src="assets/week_conversion.png" width="48%" alt="Weekly Conversion" />
  <img src="assets/correlation_matrix.png" width="48%" alt="Feature Correlation Matrix" />
</p>

---

## 4. Machine Learning Pipeline & Model Evaluation

### Preprocessing & Feature Engineering
- **Leak-Free Pipeline**: Implemented via `scikit-learn` `ColumnTransformer` and `Pipeline` so all transformations fit strictly on training data:
  - **Engineered Features**: `total_loan` (`housing + loan`) and `is_contact` (binary prior-contact indicator from `pdays`).
  - **Cardinality & Imputation**: Grouped rare jobs (<5%) into `other` and imputed `unknown` education with mode (`secondary`).
  - **Encoding & Scaling**: Ordinal encoding for `month`, `OneHotEncoder(drop='first')` for `job`, `education`, `marital`, `StandardScaler` for numerical features in linear/distance-based models, and multicollinearity pruning ($|r| > 0.7$).

### Model Comparison Summary (Test Set)

| Model | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned)** | **78.31%** | 55.51% | **0.6497** | **0.7659** | **Selected Champion** |
| **Decision Tree (Tuned)** | 76.61% | 53.39% | 0.6293 | 0.7446 | Runner-Up |
| **Logistic Regression** (`balanced`) | 65.06% | 62.35% | 0.6368 | 0.7009 | Baseline Linear |
| **Gaussian Naive Bayes** | 60.76% | **66.77%** | 0.6362 | 0.6862 | High Recall |
| **K-Nearest Neighbors (KNN)** | 58.11% | 50.84% | 0.5423 | 0.6107 | Unscaled Baseline |

![Random Forest Confusion Matrix](assets/rf_confusion_matrix.png)

> **Why Precision?** In outbound telemarketing, False Positives represent wasted agent hours and customer fatigue. Optimizing **Precision (78.31%)** ensures nearly 4 out of 5 dialed leads convert into term deposit subscriptions.

---

## 5. Strategic Recommendations & Campaign Playbook

### Target Customer Personas

| Segment | Age Bracket | Occupation & Marital Profile | Minimum Balance Threshold | Rationale |
| :--- | :---: | :--- | :---: | :--- |
| **1. Senior Retirees** | **60+** | Retired (Married / Unmarried) | **>= $1,400** | Highest liquidity and deposit propensity despite marital obligations. |
| **2. Young Professionals** | **21–30** | Management (Single) | **>= $450** | Lowest loan/mortgage burden and strong disposable income growth. |

### Execution Cadence
1. **Quarterly Focus**: Prioritize campaign budget in **Q1 (January, February, March)**.
2. **Week 1 — Awareness**: Send **1x Email + Push Notification** during the first week of the month to prime target personas.
3. **Week 2 — Conversion**: Execute **1x Direct Phone Call** during the second week of the month, capping total outreach at **1–3 contacts** per customer.

---

## 6. Repository Structure & Setup

```text
Bank_Marketing_Campaign_Using_Machine_Learning/
├── assets/                                            # EDA, correlation & confusion matrix charts
├── Bank_Marketing_Campaign_using_Machine_Learning.ipynb # Reproducible, end-to-end English notebook
├── requirements.txt                                   # Python dependencies
├── .gitignore
└── README.md
```

### Quick Start
```bash
git clone https://github.com/Makrufkasr/Bank_Marketing_Campaign_Using_Machine_Learning.git
cd Bank_Marketing_Campaign_Using_Machine_Learning
pip install -r requirements.txt
jupyter notebook Bank_Marketing_Campaign_using_Machine_Learning.ipynb
```

---

## Author
- **Makruf Kausar Mulyana**
- [LinkedIn](https://www.linkedin.com/in/makrufkausar/) • [GitHub](https://github.com/Makrufkasr) • [Portfolio](https://makrufkausar.basecampmeera.cloud)
