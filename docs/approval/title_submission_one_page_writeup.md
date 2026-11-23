# M.Tech Dissertation: Title Submission & One-Page Project Write-up

---

### Candidate & Project Meta Details
- **Candidate Name:** [Your Name]
- **Roll Number / PRN:** [Your Roll Number]
- **Degree / Specialization:** M.Tech in Computer Science / Information Security / Cyber Security
- **Department:** Department of Computer Science & Engineering
- **Academic Year / Semester:** 2026-2027 / Semester III - IV
- **Course & Section:** M.Tech Project Phase-I / Phase-II
- **Date of Submission:** November 2026
- **Assigned Batch No:** [To be assigned by Coordinator]
- **Faculty Guide / Supervisor:** [Guide Name, Designation]

---

### Project Title
**"Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection"**

---

### 1. Introduction and Problem Statement
Phishing represents one of the most prolific and devastating vectors of cybercrime, accounting for substantial financial loss, credential compromise, and corporate espionage. Conventional defensive mechanisms predominantly rely on reactive blacklist databases (e.g., Google Safe Browsing, PhishTank) or simplistic heuristics. However, modern zero-day phishing websites are engineered to be ephemeral—often remaining active for only 4 to 24 hours—while utilizing automated domain generation algorithms (DGAs), legitimate content delivery networks (CDNs), free SSL/TLS certificates (Let's Encrypt), and obfuscated JavaScript to evade signature-based detection.

Furthermore, machine learning solutions in contemporary literature suffer from three critical bottlenecks:
1. **Single-Source Fragility:** Heavy reliance solely on lexical URL features or content alone leads to catastrophic degradation when adversaries obfuscate URLs or mimic legitimate layout templates.
2. **Concept Drift & Poor Zero-Day Generalization:** Standard random k-fold cross-validation inflates benchmark performance due to temporal data leakage, failing drastically when faced with real-world, newly emerging phishing campaigns.
3. **Black-Box Opacity:** High-performing ensembles lack transparency, making it difficult for Security Operations Center (SOC) analysts to comprehend or trust automated classification decisions.

---

### 2. Research Objectives
The primary objectives of this research dissertation are:
1. **Multi-Source Feature Pipeline:** Design a resilient feature extraction engine integrating four orthogonal feature dimensions: (i) URL lexical statistics, (ii) host, DNS, and WHOIS registration metadata, (iii) SSL/TLS certificate attributes, and (iv) DOM / HTML-JavaScript structural cues.
2. **Stacked Ensemble Architecture:** Construct a heterogeneous stacking ensemble incorporating Random Forest, XGBoost, and LightGBM as primary base learners, coupled with a meta-learner (e.g., Logistic Regression with out-of-fold calibration) to optimize classification accuracy and minimize False Positive Rates (FPR).
3. **Temporal Evaluation for Zero-Day Validation:** Benchmark the proposed framework against standard random splits and temporal splits using verified feeds (PhishTank, OpenPhish, Tranco Top 1M) to quantitatively substantiate zero-day generalization.
4. **Explainable AI (XAI) Integration:** Implement SHAP (SHapley Additive exPlanations) to provide global feature attributions and real-time local instance explanations for actionable threat forensics.
5. **Operational Prototyping:** Implement an interactive web application allowing SOC analysts and end users to inspect live URLs, view probability scores, and interpret individual risk drivers.

---

### 3. Proposed Methodology & Architecture
The framework encompasses five sequential stages:
1. **Data Ingestion & Hygiene:** Continuous aggregation of live phishing URLs from PhishTank and OpenPhish alongside verified benign samples from the Tranco Top-Sites list. Strict deduplication by apex domain and timestamp recording.
2. **Feature Fusion Engine:** Automated concurrent extraction of lexical entropy, domain lifetime, SSL certificate validity, external form targets, iframe injection patterns, and JavaScript obfuscation metrics.
3. **Leak-Free Preprocessing:** Application of mutual information and SHAP-based feature pruning, robust scaling, and domain-isolated temporal partitioning.
4. **Stacking Ensemble Learning:** Generation of out-of-fold meta-features across base estimators optimized via Bayesian Optimization (Optuna), preventing data leakage during meta-classifier training.
5. **Model Interpretation & Deployment:** Generation of TreeSHAP summary force plots and deployment through a lightweight Streamlit interface.

---

### 4. Novelty and Expected Contributions
- **Temporal Zero-Day Protocol:** A rigorous benchmark demonstrating resilience against newly emerged attacks without cross-temporal data contamination.
- **Resilient Multi-Source Representation:** Superior detection under evasive attacker scenarios where one or more feature modalities are spoofed or masked.
- **High Precision with Actionable Interpretability:** Minimization of false alarms while providing interpretable visual audit trails for security analysts.
- **Target Publication:** Submission of experimental findings to a reputable Scopus / Web of Science indexed conference or journal.

---

### 5. Guide & Coordinator Sign-off

| Role | Name | Signature | Date |
|:---|:---|:---|:---|
| **Student Candidate** | ____________________ | ____________________ | ____/____/2026 |
| **Faculty Guide** | ____________________ | ____________________ | ____/____/2026 |
| **Project Coordinator** | ____________________ | ____________________ | ____/____/2026 |
