# Phase 11: 3-Minute Live Evaluation & Defense Demo Script

**Project:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  
**Student:** Harikrishnan B (M.Tech CSE, Dr. M.G.R. Educational and Research Institute)  
**Presenter:** Harikrishnan B  
**Target Duration:** Exactly 3 Minutes (180 Seconds)  
**Target Audience:** Viva Voce Committee / Technical Reviewers

---

## 1. Chronological 3-Minute Presentation Timeline

### 0:00 – 0:35 | Slide / Screen: Architecture & Problem Motivation
- **Spoken Narrative:**
  > *"Respected committee members, traditional phishing filters rely heavily on static blacklists, which fail against zero-day campaigns that stay alive for less than 24 hours. In this research, we designed an end-to-end multi-source feature fusion architecture. We combine lexical URL structure, WHOIS, DNS, SSL security certificates, and DOM markers into a heterogeneous stacking ensemble of Random Forest, XGBoost, and LightGBM, governed by a Platt-calibrated Logistic Regression meta-learner at threshold $\tau = 0.09$."*

### 0:35 – 1:20 | Screen: Live Interactive Streamlit Interface
- **Action:** Open browser at `http://localhost:8501`. Point out the system metadata in the sidebar (calibrated threshold $\tau = 0.09$, model version, sandboxed execution policy).
- **Spoken Narrative:**
  > *"Here is our live Streamlit inspection dashboard. To guarantee operational safety, this application strictly runs in a sandboxed mode: target HTML is never rendered, scripts are never executed, and external iframes are disabled to eliminate drive-by malware risks."*
- **Action:** Click the preset button: `Example: Legitimate Portal (Tranco)`. Click **Inspect URL**.
- **Observation:** Green badge displays `LEGITIMATE WEBSITE`, Phishing Probability: `2.4%`, Latency: `< 15 ms`.
- **Spoken Narrative:**
  > *"When inspecting this legitimate corporate URL, the system returns a verdict in under 15 milliseconds. Notice our Explainable AI layer: TreeSHAP indicates that standard character length and low hostname entropy actively lower suspicion towards 0%."*

### 1:20 – 2:05 | Screen: Phishing Detection & Explainability (RQ4)
- **Action:** Click `Example: Inert Phishing Sample #1` (`https://bank-verify1.com/login`). Click **Inspect URL**.
- **Observation:** Red alert badge displays `PHISHING SITE DETECTED`, Phishing Probability: `98.0%`.
- **Spoken Narrative:**
  > *"Now evaluating an active phishing sample targeting banking credentials: the calibrated stacking model flags this with 98.0% probability. Critically, we address Research Question 4 by unpacking the black box: TreeSHAP isolates the high character randomness in the hostname and deceptive authentication tokens as the primary drivers pushing the prediction over the 0.09 decision boundary."*

### 2:05 – 2:40 | Screen: Edge-Case Handling & Graceful Degradation
- **Action:** Enter a live disconnected URL or trigger an unreachable host (`https://inactive-expired-phish-domain.xyz/bank`).
- **Spoken Narrative:**
  > *"In real-world SOC deployments, phishing domains are frequently taken down within hours. When live network fetches fail, our system does not crash or generate false positives; it gracefully degrades to offline lexical evaluation, setting an explicit 'partial features' diagnostic warning for the analyst."*

### 2:40 – 3:00 | Conclusion & Limitations
- **Spoken Narrative:**
  > *"In conclusion, our framework achieves perfect cross-validated separability on our benchmark cohort, executes in milliseconds, and provides interpretable attribution. Thank you, and I look forward to your questions."*

---

## 2. Contingency Plan: Offline / No-Network Fallback

If live internet connectivity is unavailable during the viva examination:
1. **Disable Network Probing:** Leave the checkbox *"Enable live network probing"* **unchecked**. The pipeline executes completely offline in local memory using the pre-extracted features and cached TreeExplainers (`app/predictor.py`).
2. **Pre-Cached Local API:** Run `uvicorn app.api:app --host 127.0.0.1 --port 8000` locally. It requires zero external DNS or internet access.
3. **Backup Pre-Saved Predictions:** If hardware fails completely, all 36 multi-model prediction ledgers are preserved in [`results/predictions/`](file:///D:/paperpoject/results/predictions/) and visual plots in [`results/figures/`](file:///D:/paperpoject/results/figures/).

---

## 3. Defense Guidelines: Explaining Limitations & Live Discrepancies

If a live query produces an unexpected or borderline result, address it with academic rigor:
- **If a legitimate site is flagged (False Positive):**
  > *"Our decision threshold $\tau = 0.09$ is explicitly calibrated via Platt scaling to prioritize high sensitivity (minimizing false negatives in critical environments). As documented in our feature audit (`results/feature_audit.md`), brand-new domains under 30 days old lack historical WHOIS reputation, which temporarily elevates their suspicion score until domain longevity is established."*
- **On Explainability Scope:**
  > *"SHAP highlights the mathematical features driving the tree ensemble's internal decisions; it identifies statistical markers rather than legal proof of attacker motivation."*
- **On Concept Drift:**
  > *"The model was trained on threat feeds through September 2026. Attackers continually adapt URL obfuscation techniques, which is why periodic retraining via our automated pipeline (`src/train_proposed.py`) is essential."*
