import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

st.set_page_config(
    page_title="Institutional Credit Risk & Ind AS 109 ECL Engine",
    layout="wide"
)

# ==============================================================================
# 1. REALISTIC BANKING DATA GENERATOR (WITH TIME VINTAGES & COLLATERAL)
# ==============================================================================
@st.cache_data
def generate_vintage_loan_data(n_samples=8000, seed=42):
    np.random.seed(seed)
    
    # Origination cohorts for Out-of-Time (OOT) validation
    cohorts = np.random.choice(
        ["2022_Train", "2023_Train", "2024_OOT"],
        size=n_samples,
        p=[0.40, 0.35, 0.25]
    )
    
    annual_income = np.random.lognormal(mean=13.5, sigma=0.55, size=n_samples)
    annual_income = np.clip(annual_income, 250000, 6000000)
    
    loan_amount = annual_income * np.random.uniform(0.2, 2.2, size=n_samples)
    loan_amount = np.clip(loan_amount, 50000, 5000000)
    
    dti = np.random.beta(2.2, 4.5, size=n_samples) * 75
    credit_utilization = np.random.beta(2.0, 3.0, size=n_samples) * 100
    age = np.random.randint(21, 65, size=n_samples)
    inquiries_6m = np.random.poisson(lam=1.2, size=n_samples)
    dpd_current = np.random.choice([0, 15, 45, 95], size=n_samples, p=[0.84, 0.08, 0.05, 0.03])
    collateral_ltv = np.random.uniform(0.0, 0.90, size=n_samples) # 0 = unsecured
    tenure_years = np.random.choice([1, 2, 3, 5], size=n_samples, p=[0.15, 0.25, 0.35, 0.25])
    
    # Mild macro shift in 2024 OOT cohort to test PSI drift
    oot_mask = (cohorts == "2024_OOT")
    dti[oot_mask] = np.clip(dti[oot_mask] * 1.06, 0, 85)
    
    # Latent log-odds of 12-month default
    logit = (
        -3.6
        + 0.038 * dti
        + 0.022 * credit_utilization
        + 0.32 * inquiries_6m
        - 0.022 * (age - 21)
        - 0.45 * np.log(annual_income / 500000)
        + 0.35 * (loan_amount / annual_income)
        + np.where(oot_mask, 0.12, 0.0)
    )
    prob_default = 1 / (1 + np.exp(-logit))
    default_12m = np.random.binomial(1, prob_default)
    
    # Dynamic LGD based on collateral coverage (Secured vs Unsecured)
    # Unsecured (collateral_ltv == 0) ~ 60% LGD; Secured ~ 20% to 45% LGD
    lgd = np.where(
        collateral_ltv == 0,
        np.random.uniform(0.55, 0.70, size=n_samples),
        np.clip(0.18 + 0.35 * collateral_ltv + np.random.normal(0, 0.04, size=n_samples), 0.15, 0.65)
    )
    
    df = pd.DataFrame({
        "cohort": cohorts,
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "dti": dti,
        "credit_utilization": credit_utilization,
        "age": age,
        "inquiries_6m": inquiries_6m,
        "dpd_current": dpd_current,
        "collateral_ltv": collateral_ltv,
        "tenure_years": tenure_years,
        "lgd": lgd,
        "default": default_12m
    })
    return df

# ==============================================================================
# 2. WOE / IV SCORECARD & PSI DRIFT ENGINE
# ==============================================================================
def compute_woe_iv(df_train, df_oot, feature, bins, target="default"):
    train_binned = pd.cut(df_train[feature], bins=bins, include_lowest=True)
    oot_binned = pd.cut(df_oot[feature], bins=bins, include_lowest=True)
    
    grouped = df_train.groupby(train_binned, observed=False)[target].agg(["count", "sum"])
    grouped["non_events"] = grouped["count"] - grouped["sum"]
    
    total_events = grouped["sum"].sum()
    total_non_events = grouped["non_events"].sum()
    
    grouped["dist_event"] = np.maximum(grouped["sum"] / total_events, 0.0001)
    grouped["dist_non_event"] = np.maximum(grouped["non_events"] / total_non_events, 0.0001)
    grouped["woe"] = np.log(grouped["dist_non_event"] / grouped["dist_event"])
    grouped["iv_component"] = (grouped["dist_non_event"] - grouped["dist_event"]) * grouped["woe"]
    
    iv = grouped["iv_component"].sum()
    woe_map = grouped["woe"].to_dict()
    
    train_woe = train_binned.map(woe_map).astype(float)
    oot_woe = oot_binned.map(woe_map).astype(float)
    return train_woe, oot_woe, iv, woe_map

def calculate_psi(expected_scores, actual_scores, buckets=10):
    breakpoints = np.linspace(300, 850, buckets + 1)
    expected_counts = np.histogram(expected_scores, bins=breakpoints)[0] / len(expected_scores)
    actual_counts = np.histogram(actual_scores, bins=breakpoints)[0] / len(actual_scores)
    
    expected_counts = np.maximum(expected_counts, 0.0001)
    actual_counts = np.maximum(actual_counts, 0.0001)
    
    psi = np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    return psi

@st.cache_resource
def train_institutional_scorecard(df):
    df_train = df[df["cohort"].isin(["2022_Train", "2023_Train"])].copy()
    df_oot = df[df["cohort"] == "2024_OOT"].copy()
    
    bin_specs = {
        "dti": [-np.inf, 15, 25, 35, 45, np.inf],
        "credit_utilization": [-np.inf, 20, 40, 60, 80, np.inf],
        "inquiries_6m": [-np.inf, 0, 1, 2, 3, np.inf],
        "annual_income": [-np.inf, 500000, 1000000, 2000000, np.inf],
        "age": [-np.inf, 26, 35, 48, np.inf]
    }
    
    X_train_woe = pd.DataFrame(index=df_train.index)
    X_oot_woe = pd.DataFrame(index=df_oot.index)
    iv_summary = {}
    woe_maps = {}
    
    for feat, bins in bin_specs.items():
        tr_w, oot_w, iv, w_map = compute_woe_iv(df_train, df_oot, feat, bins)
        X_train_woe[f"{feat}_woe"] = tr_w
        X_oot_woe[f"{feat}_woe"] = oot_w
        iv_summary[feat] = round(iv, 4)
        woe_maps[feat] = (bins, w_map)
        
    clf = LogisticRegression()
    clf.fit(X_train_woe, df_train["default"])
    
    # Scorecard Scaling (Target=600 at Odds=50:1, PDO=20)
    pdo = 20
    target_score = 600
    target_odds = 50
    factor = pdo / np.log(2)
    offset = target_score - factor * np.log(target_odds)
    
    def score_from_pd(pd_arr):
        odds = (1 - pd_arr) / np.maximum(pd_arr, 1e-6)
        return np.clip(np.round(offset + factor * np.log(odds)), 300, 850)
    
    df_train["pd_12m"] = clf.predict_proba(X_train_woe)[:, 1]
    df_train["credit_score"] = score_from_pd(df_train["pd_12m"])
    
    df_oot["pd_12m"] = clf.predict_proba(X_oot_woe)[:, 1]
    df_oot["credit_score"] = score_from_pd(df_oot["pd_12m"])
    
    # Validation Metrics (Out-of-Time)
    auc_oot = roc_auc_score(df_oot["default"], df_oot["pd_12m"])
    gini_oot = 2 * auc_oot - 1
    fpr, tpr, _ = roc_curve(df_oot["default"], df_oot["pd_12m"])
    ks_oot = np.max(tpr - fpr)
    psi_val = calculate_psi(df_train["credit_score"], df_oot["credit_score"])
    
    # Feature weights for Reason Code attribution
    feature_coefs = dict(zip(bin_specs.keys(), clf.coef_[0]))
    
    metrics = {
        "auc_oot": auc_oot,
        "gini_oot": gini_oot,
        "ks_oot": ks_oot,
        "psi": psi_val,
        "iv_summary": iv_summary,
        "offset": offset,
        "factor": factor,
        "intercept": clf.intercept_[0],
        "feature_coefs": feature_coefs
    }
    return clf, woe_maps, df_train, df_oot, metrics

# ==============================================================================
# 3. IND AS 109 / IFRS 9 MARKOV TRANSITION MATRIX (LIFETIME PD)
# ==============================================================================
TRANSITION_MATRIX = np.array([
    # To:   A      B      C      D     Default
    [0.910, 0.065, 0.015, 0.005, 0.005], # From A
    [0.045, 0.855, 0.070, 0.015, 0.015], # From B
    [0.010, 0.060, 0.810, 0.075, 0.045], # From C
    [0.002, 0.018, 0.070, 0.770, 0.140], # From D
    [0.000, 0.000, 0.000, 0.000, 1.000], # Absorbing Default
])

GRADE_INDEX = {"A (Low Risk)": 0, "B (Moderate)": 1, "C (Watchlist)": 2, "D (Subprime)": 3}

def assign_grade(score):
    if score >= 720:
        return "A (Low Risk)"
    elif score >= 650:
        return "B (Moderate)"
    elif score >= 580:
        return "C (Watchlist)"
    else:
        return "D (Subprime)"

def compute_lifetime_pd(grade_label, remaining_years, pd_12m_calibrated):
    idx = GRADE_INDEX[grade_label]
    # Scale row transition default probability to match borrower's specific 12m PD
    mat = TRANSITION_MATRIX.copy()
    base_12m_pd = mat[idx, 4]
    scale = pd_12m_calibrated / max(base_12m_pd, 1e-5)
    
    new_def = np.clip(mat[idx, 4] * scale, 0.001, 0.95)
    rem_prob = 1.0 - new_def
    non_def_sum = np.sum(mat[idx, :4])
    mat[idx, :4] = mat[idx, :4] * (rem_prob / non_def_sum)
    mat[idx, 4] = new_def
    
    mat_t = np.linalg.matrix_power(mat, int(remaining_years))
    return float(mat_t[idx, 4])

# ==============================================================================
# 4. STREAMLIT UI & INTERACTIVE ANALYTICS
# ==============================================================================
df_all = generate_vintage_loan_data()
clf, woe_maps, df_train, df_oot, metrics = train_institutional_scorecard(df_all)

st.title("Institutional Credit Risk & Ind AS 109 ECL Engine")
st.caption("FRM Part 1 Capstone Upgrade | WoE Scorecard • Out-of-Time (OOT) & PSI Validation • Reason Codes • Stage 1/2/3 Lifetime ECL")

tab1, tab2, tab3 = st.tabs([
    "1. Underwriting & Adverse Reason Codes",
    "2. Ind AS 109 / IFRS 9 Staging & Stress ECL",
    "3. Out-of-Time Validation & PSI Drift"
])

# ------------------------------------------------------------------------------
# TAB 1: UNDERWRITING SIMULATOR + ADVERSE ACTION REASON CODES
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Single Borrower Credit Decision & Explainability")
    col_in, col_out = st.columns([1.1, 1.4])
    
    with col_in:
        inc = st.slider("Annual Income (₹)", 300000, 5000000, 1100000, step=50000)
        loan_amt = st.slider("Requested Loan / EAD (₹)", 50000, 4000000, 750000, step=25000)
        dti_in = st.slider("Debt-to-Income Ratio (%)", 0.0, 80.0, 34.0, step=1.0)
        util_in = st.slider("Revolving Credit Utilization (%)", 0.0, 100.0, 48.0, step=2.0)
        inq_in = st.slider("Hard Credit Inquiries (Last 6M)", 0, 8, 2)
        age_in = st.slider("Applicant Age", 21, 65, 31)
        ltv_in = st.slider("Collateral LTV (0% = Unsecured)", 0, 90, 0, step=5)
        tenure_in = st.selectbox("Loan Tenure (Years)", [1, 2, 3, 5], index=2)
        
    # Transform single borrower inputs via WoE & compute feature point impacts
    borrower_raw = {
        "dti": dti_in,
        "credit_utilization": util_in,
        "inquiries_6m": inq_in,
        "annual_income": inc,
        "age": age_in
    }
    
    woe_vec = []
    reason_impacts = []
    human_names = {
        "dti": f"Debt-to-Income Ratio ({dti_in:.0f}%)",
        "credit_utilization": f"Credit Utilization ({util_in:.0f}%)",
        "inquiries_6m": f"Recent Credit Inquiries ({inq_in})",
        "annual_income": f"Verified Annual Income (₹{inc:,.0f})",
        "age": f"Credit History / Age ({age_in} yrs)"
    }
    
    for feat, (bins, w_map) in woe_maps.items():
        b_cat = pd.cut([borrower_raw[feat]], bins=bins, include_lowest=True)[0]
        w_val = float(w_map[b_cat])
        woe_vec.append(w_val)
        
        # Score contribution vs neutral WoE = 0
        # Higher negative coef * woe reduces log-odds of default -> increases score
        coef = metrics["feature_coefs"][feat]
        score_delta = -metrics["factor"] * coef * w_val
        reason_impacts.append((human_names[feat], score_delta, w_val))
        
    X_single = pd.DataFrame([woe_vec], columns=[f"{f}_woe" for f in woe_maps.keys()])
    pd_12m = float(clf.predict_proba(X_single)[0, 1])
    odds_single = (1 - pd_12m) / max(pd_12m, 1e-6)
    score_single = int(np.clip(np.round(metrics["offset"] + metrics["factor"] * np.log(odds_single)), 300, 850))
    grade_single = assign_grade(score_single)
    
    # Dynamic LGD from collateral LTV
    lgd_single = 0.62 if ltv_in == 0 else np.clip(0.18 + 0.35 * (ltv_in / 100.0), 0.15, 0.65)
    lifetime_pd = compute_lifetime_pd(grade_single, tenure_in, pd_12m)
    ecl_12m = pd_12m * lgd_single * loan_amt
    
    with col_out:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Credit Score", f"{score_single} / 850", grade_single)
        m2.metric("12-Month PD", f"{pd_12m:.2%}")
        m3.metric(f"{tenure_in}Y Lifetime PD", f"{lifetime_pd:.2%}")
        m4.metric("Collateral LGD", f"{lgd_single:.1%}")
        
        if score_single >= 650 and dti_in <= 45:
            st.success(f"**DECISION: APPROVE** — Standard pricing tier. 12M Expected Loss: **₹{ecl_12m:,.0f}**")
        elif score_single >= 580:
            st.warning(f"**DECISION: REFER / MANUAL UNDERWRITE** — Require collateral or co-applicant. 12M ECL: **₹{ecl_12m:,.0f}**")
        else:
            st.error(f"**DECISION: DECLINE** — Exceeds risk appetite cutoff (Score < 580). 12M ECL: **₹{ecl_12m:,.0f}**")
            
        st.markdown("#### Regulatory Explainability: Top Scorecard Drivers (Reason Codes)")
        reason_df = pd.DataFrame(reason_impacts, columns=["Risk Factor", "Score Impact (Pts)", "WoE"])
        reason_df = reason_df.sort_values("Score Impact (Pts)", ascending=True)
        reason_df["Direction"] = np.where(reason_df["Score Impact (Pts)"] < 0, "Adverse (Risk Increasing)", "Favorable (Risk Reducing)")
        reason_df["Score Impact (Pts)"] = reason_df["Score Impact (Pts)"].round(1)
        reason_df["WoE"] = reason_df["WoE"].round(3)
        st.dataframe(reason_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 2: IND AS 109 / IFRS 9 STAGING & MACRO STRESS TEST
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Ind AS 109 / IFRS 9 Staging & Macroeconomic Stress Testing")
    st.markdown(
        "Classifies the **2024 Out-of-Time Portfolio** into **Stage 1 (12-Month ECL)**, "
        "**Stage 2 (Significant Increase in Credit Risk -> Lifetime ECL)**, and **Stage 3 (NPA / 90+ DPD)**."
    )
    
    sc1, sc2 = st.columns(2)
    pd_shock = sc1.slider("Macroeconomic PD Shock Multiplier (Recession Stress)", 1.0, 2.5, 1.35, step=0.05)
    lgd_haircut = sc2.slider("Collateral Valuation Haircut (+LGD %)", 0.0, 20.0, 5.0, step=1.0) / 100.0
    
    port = df_oot.copy()
    port["grade"] = port["credit_score"].apply(assign_grade)
    
    # IFRS 9 / Ind AS 109 Staging Rules
    # Stage 3: DPD >= 90
    # Stage 2: DPD between 31-89 OR Credit Score < 610 (SICR proxy)
    # Stage 1: Performing
    conditions = [
        port["dpd_current"] >= 90,
        (port["dpd_current"] >= 31) | (port["credit_score"] < 610)
    ]
    port["stage"] = np.select(conditions, ["Stage 3 (NPA - Lifetime)", "Stage 2 (SICR - Lifetime)"], default="Stage 1 (Performing - 12M)")
    
    # Baseline vs Stressed PD
    port["base_pd_12m"] = np.where(port["stage"] == "Stage 3 (NPA - Lifetime)", 1.0, port["pd_12m"])
    port["stress_pd_12m"] = np.where(
        port["stage"] == "Stage 3 (NPA - Lifetime)",
        1.0,
        np.clip(port["pd_12m"] * pd_shock, 0, 0.98)
    )
    
    # Lifetime PD for Stage 2 & Stage 3; 12-Month PD for Stage 1
    port["base_horizon_pd"] = [
        1.0 if stg == "Stage 3 (NPA - Lifetime)"
        else (compute_lifetime_pd(grd, ten, p12) if stg == "Stage 2 (SICR - Lifetime)" else p12)
        for stg, grd, ten, p12 in zip(port["stage"], port["grade"], port["tenure_years"], port["base_pd_12m"])
    ]
    
    port["stress_horizon_pd"] = [
        1.0 if stg == "Stage 3 (NPA - Lifetime)"
        else (compute_lifetime_pd(grd, ten, p12) if stg == "Stage 2 (SICR - Lifetime)" else p12)
        for stg, grd, ten, p12 in zip(port["stage"], port["grade"], port["tenure_years"], port["stress_pd_12m"])
    ]
    
    port["base_ecl"] = port["base_horizon_pd"] * port["lgd"] * port["loan_amount"]
    port["stress_ecl"] = port["stress_horizon_pd"] * np.clip(port["lgd"] + lgd_haircut, 0, 1.0) * port["loan_amount"]
    
    total_ead = port["loan_amount"].sum()
    base_ecl_sum = port["base_ecl"].sum()
    stress_ecl_sum = port["stress_ecl"].sum()
    
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2024 OOT Portfolio EAD", f"₹{total_ead/1e7:.2f} Cr")
    k2.metric("Baseline Ind AS 109 ECL", f"₹{base_ecl_sum/1e7:.2f} Cr", f"{base_ecl_sum/total_ead:.2%} of EAD")
    k3.metric("Stressed ECL Reserve", f"₹{stress_ecl_sum/1e7:.2f} Cr", f"+₹{(stress_ecl_sum - base_ecl_sum)/1e7:.2f} Cr")
    k4.metric("ECL Coverage Jump", f"{stress_ecl_sum/total_ead:.2%}", f"+{(stress_ecl_sum - base_ecl_sum)/total_ead:.2%}")
    
    stage_summary = port.groupby("stage").agg(
        Loan_Count=("loan_amount", "count"),
        Total_EAD_Cr=("loan_amount", lambda x: round(x.sum() / 1e7, 2)),
        Avg_Effective_PD=("base_horizon_pd", lambda x: f"{x.mean():.2%}"),
        Baseline_ECL_Cr=("base_ecl", lambda x: round(x.sum() / 1e7, 2)),
        Stressed_ECL_Cr=("stress_ecl", lambda x: round(x.sum() / 1e7, 2))
    ).reset_index()
    
    st.dataframe(stage_summary, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: OUT-OF-TIME (OOT) VALIDATION & PSI MODEL DRIFT
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Model Validation: Out-of-Time (OOT) Discriminatory Power & Stability")
    
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("OOT ROC-AUC", f"{metrics['auc_oot']:.3f}", "Target > 0.70")
    v2.metric("OOT Gini Coefficient", f"{metrics['gini_oot']:.3f}", "Target > 0.40")
    v3.metric("OOT KS Statistic", f"{metrics['ks_oot']:.3f}", "Target > 0.30")
    psi_status = "Stable (<0.10)" if metrics["psi"] < 0.10 else ("Monitor (0.10-0.25)" if metrics["psi"] < 0.25 else "Drift Alert (>0.25)")
    v4.metric("Population Stability (PSI)", f"{metrics['psi']:.4f}", psi_status)
    
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Information Value (IV) Feature Strength")
        iv_df = pd.DataFrame(
            [(k, v, "Strong" if v >= 0.3 else ("Medium" if v >= 0.1 else "Weak")) for k, v in metrics["iv_summary"].items()],
            columns=["Feature", "Information Value (IV)", "Predictive Tier"]
        ).sort_values("Information Value (IV)", ascending=False)
        st.dataframe(iv_df, use_container_width=True, hide_index=True)
        
    with c_right:
        st.markdown("#### Score Distribution Shift (2022-23 Train vs. 2024 OOT)")
        bins_plot = np.linspace(300, 850, 12)
        tr_hist = np.histogram(df_train["credit_score"], bins=bins_plot)[0] / len(df_train)
        oot_hist = np.histogram(df_oot["credit_score"], bins=bins_plot)[0] / len(df_oot)
        labels = [f"{int(bins_plot[i])}-{int(bins_plot[i+1])}" for i in range(len(bins_plot)-1)]
        shift_df = pd.DataFrame({
            "Score Band": labels,
            "2022-23 Train %": tr_hist,
            "2024 OOT %": oot_hist
        }).set_index("Score Band")
        st.bar_chart(shift_df)
