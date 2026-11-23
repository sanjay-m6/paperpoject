# Robustness & Feature-Space Evasion Sensitivity Report

> [!IMPORTANT]
> **Methodological Disclaimer:** The experiments documented herein represent **feature-space perturbations** > designed to stress-test classifier decision boundaries under attribute manipulation. They do not constitute > live, end-to-end adversarial attacks on web servers or browser rendering engines.

## 1. Feature Perturbation Simulation Protocol

Three evasion scenarios were applied to the Temporal Zero-Day test set (12 phishing, 13 legitimate):
1. **Scenario A (URL Lexical Obfuscation):** Simulates an attacker stripping obvious credential keywords (`login`, `verify`, `bank`), appending 2 subdomains, adding 4 hyphens, and padding path length by 50 characters.
2. **Scenario B (Content Neutralization):** Simulates an attacker removing visible `<input type='password'>` fields, neutralizing external form actions, and inflating external legitimate links (`ext_link_ratio = 0.85`).
3. **Scenario C (Combined Evasion):** Concurrently modifies both lexical attributes and DOM content cues.

## 2. Empirical Robustness Matrix

| Evasion Scenario | Proposed Stacking Recall | Proposed F1 | URL-Only Model Recall | URL-Only F1 | Proposed Recall Advantage |
|---|:---:|:---:|:---:|:---:|:---:|
| **Baseline (Unperturbed)** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | **0.0000** |
| **Scenario A (URL Lexical Evasion)** | **1.0000** | 1.0000 | 0.3333 | 0.5000 | **+0.6667** |
| **Scenario B (Content Neutralization)** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | **0.0000** |
| **Scenario C (Combined Evasion)** | **1.0000** | 1.0000 | 0.3333 | 0.5000 | **+0.6667** |

---

## 3. Defense-in-Depth Analysis

- **Why Single-Modality URL Classifiers Fail:** When an attacker strips suspicious tokens and lengthens URL paths, the URL-only model suffers an immediate drop in recall because its primary decision splits are neutralized.
- **The Multi-Source Defense Advantage:** Even when an attacker crafts a benign-looking URL string and neutralizes DOM form actions, the Proposed Stacking Ensemble remains protected by **orthogonal non-malleable features**: domain registration age (`dom_domain_age_days`), DNS records, and SSL certificate validity lifespans.
- **Conclusion:** Multi-source feature fusion provides essential defense-in-depth: an attacker cannot easily forge a 10-year domain age or an enterprise EV certificate simply by rewriting HTML forms or URL paths.
