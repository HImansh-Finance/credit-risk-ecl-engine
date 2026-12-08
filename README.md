# Institutional Credit Risk & Ind AS 109 / IFRS 9 ECL Engine

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FRM Part 1](https://img.shields.io/badge/GARP-FRM%20Part%201%20Aligned-darkgreen.svg)](https://www.garp.org/frm)

An interactive, end-to-end **Retail Credit Risk Scorecard & Expected Credit Loss (ECL) Engine** built in Python and Streamlit. Designed around institutional banking standards and **Ind AS 109 / IFRS 9** accounting frameworks, this tool demonstrates Probability of Default (PD) modeling, Weight of Evidence (WoE) binning, collateral-driven Loss Given Default (LGD), multi-year Markov rating migrations, and Out-of-Time (OOT) model drift validation.

> **Live Interactive App:** *[Insert your Streamlit Community Cloud URL here after deploying]*

---

## 1. Business Problem & Regulatory Context
Retail banks and NBFCs must balance loan portfolio growth against unexpected credit losses while maintaining regulatory transparency:
1. **Explainable Underwriting:** Black-box ML models fail regulatory auditability. Banks require transparent, monotonic scorecards capable of generating **Adverse Action Reason Codes** for declined applicants.
2. **Forward-Looking Provisioning (Ind AS 109 / IFRS 9):** Institutions must classify loans into **Stage 1 (12-Month ECL)**, **Stage 2 (Significant Increase in Credit Risk -> Lifetime ECL)**, and **Stage 3 (Credit-Impaired / NPA)** rather than relying solely on backward-looking incurred loss models.
3. **Model Governance & Drift:** Scorecards trained on historical cohorts degrade during macroeconomic shifts and must be continuously monitored using **Out-of-Time (OOT)** validation and the **Population Stability Index (PSI)**.

---

## 2. Core Methodology & FRM Framework

### A. Weight of Evidence (WoE) & Information Value (IV)
Raw borrower attributes (Debt-to-Income, Credit Utilization, Bureau Score, Loan-to-Value, Credit Inquiries) are discretized into risk bins and transformed via **Weight of Evidence**:

$$\text{WoE}_i = \ln\left(\frac{\%\text{ of Non-Events}_i}{\%\text{ of Events}_i}\right)$$

Feature predictive power is verified using **Information Value (IV)**:

$$\text{IV} = \sum_{i=1}^{n} (\%\text{ of Non-Events}_i - \%\text{ of Events}_i) \times \text{WoE}_i$$

### B. PD Modeling & 300–850 Scorecard Scaling
A calibrated **Logistic Regression** model estimates 12-Month Probability of Default ($\text{PD}_{12\text{m}}$) on WoE-transformed features. Log-odds are mapped onto a standard **300–850 credit score scale** using Target Score ($600$), Target Odds ($50:1$), and Points to Double the Odds ($\text{PDO} = 20$):

$$\text{Factor} = \frac{\text{PDO}}{\ln(2)}, \quad \text{Offset} = \text{Target Score} - \text{Factor} \times \ln(\text{Target Odds})$$

$$\text{Credit Score} = \text{Offset} + \text{Factor} \times \ln\left(\frac{1 - \text{PD}}{\text{PD}}\right)$$

### C. Ind AS 109 / IFRS 9 Staging & Markov Lifetime PD
Loans are assigned to impairment stages based on Days Past Due (DPD) and Significant Increase in Credit Risk (SICR):
* **Stage 1 (Performing):** $\le 30$ DPD and no SICR $\rightarrow$ **12-Month ECL**.
* **Stage 2 (Underperforming / SICR):** $31\text{--}89$ DPD or PD $\ge 2\times$ origination PD $\rightarrow$ **Lifetime ECL**.
* **Stage 3 (NPA / Default):** $\ge 90$ DPD $\rightarrow$ **Lifetime ECL** with $\text{PD} = 100\%$.

For Stage 2 exposures, cumulative multi-year Lifetime PD over tenure $T$ is projected using an annual **Markov Credit Rating Transition Matrix** ($P^T$).

### D. Expected Credit Loss (ECL) & Collateral-Driven LGD
Dynamic Loss Given Default (LGD) adjusts for collateral coverage (Loan-to-Value) and recovery haircuts, feeding into loan- and portfolio-level Expected Credit Loss:

$$\text{ECL} = \text{PD} \times \text{LGD} \times \text{EAD}$$

---

## 3. Model Validation & Governance Metrics

| Validation Metric | Banking Benchmark | Purpose |
| :--- | :--- | :--- |
| **Out-of-Time (OOT) ROC-AUC** | $> 0.72$ | Evaluates rank-ordering power on unseen future loan vintages (`2024 OOT`). |
| **Gini Coefficient** ($2\times\text{AUC}-1$) | $> 0.44$ | Standard banking measure of discriminatory power between defaults and non-defaults. |
| **Kolmogorov-Smirnov (KS)** | $> 0.30$ | Measures maximum separation between cumulative good and bad score distributions. |
| **Population Stability Index (PSI)** | $< 0.10$ (Green) | Detects covariate/score shift between training (`2022–2023`) and OOT (`2024`) cohorts. |

---

## 4. Repository Structure

```text
├── credit_risk_ecl_app.py   # Main Streamlit application (Scorecard, Ind AS 109 Staging, OOT/PSI Validation)
├── requirements.txt         # Pinned Python dependencies for Streamlit Community Cloud
└── README.md                # Project documentation and quantitative methodology
```

---

## 5. Quickstart & Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the interactive dashboard:**
   ```bash
   streamlit run credit_risk_ecl_app.py
   ```

---

## 6. Author
Built as an applied quantitative risk project following **GARP FRM Part 1** certification.
