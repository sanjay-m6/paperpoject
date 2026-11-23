# Project Title Submission Write-Up

**Title:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  
**Student Name:** Harikrishnan B  
**Degree & Department:** M.Tech Computer Science and Engineering  
**Institution:** Dr. M.G.R. Educational and Research Institute, Chennai  
**Academic Year:** 2026-2027, Odd Semester  
**Guide Name:** [Guide Name, Designation]  

---

## Problem Scenario
Phishing attacks remain a major cybersecurity threat used to steal sensitive user credentials, financial information, and personal data. Traditional defensive mechanisms primarily rely on static blacklists and simple URL filters. However, modern attackers frequently register disposable domains, use legitimate hosting services, obtain free SSL certificates, and keep websites active for only a few hours. These short-lived "zero-day" phishing websites bypass traditional blacklists and simple signature-based tools before security feeds can index them. Furthermore, existing machine learning techniques often rely only on lexical URL patterns or webpage content in isolation, making them vulnerable when attackers alter URL structures or clone legitimate website layouts. Additionally, current models are commonly evaluated on random train-test splits that hide real-world concept drift, and they operate as black-box systems without providing transparent reasons for their security warnings.

## Proposed Solution
To resolve these challenges, this project develops a hybrid multi-source feature fusion and stacked ensemble framework for zero-day phishing detection. The proposed system collects and combines features across four orthogonal sources: URL lexical properties, domain WHOIS and DNS records, SSL/TLS certificate parameters, and HTML/JavaScript webpage content. These complementary features are fused into a unified vector and supplied to a stacked ensemble architecture composed of Random Forest, XGBoost, and LightGBM as diverse base classifiers, coordinated by a Logistic Regression meta-learner to output a classification label (Legitimate or Phishing) alongside a calibrated confidence score. To measure zero-day detection realistically, the framework will be trained and evaluated using a chronological temporal split rather than standard random cross-validation. Finally, Explainable AI using SHAP (SHapley Additive exPlanations) is integrated to generate feature attribution plots that clarify the key factors driving each decision for end users and analysts.
