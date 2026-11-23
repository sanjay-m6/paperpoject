# Cross-Dataset Label Direction & Mapping Documentation

**Project:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  
**Standard Schema:** `label`: Integer binary indicator where **`1 = Phishing`** and **`0 = Legitimate`**.

---

## 1. Verified Dataset Label Mappings

| Dataset Identifier | Raw Column Name | Raw Value | Standard Harmonized Label | Verification Ground Truth Check | Mapping Rule |
|:---|:---:|:---:|:---:|:---|:---|
| **`mtech_paper`** | `label` | `1` | **`1` (Phishing)** | Matches threat feeds (PhishTank, OpenPhish) | Identity ($1 \rightarrow 1$) |
| **`mtech_paper`** | `label` | `0` | **`0` (Legitimate)** | Matches top Tranco enterprise domains | Identity ($0 \rightarrow 0$) |
| **`hf_pirocheto`** | `status` | `'phishing'` | **`1` (Phishing)** | Matches verified OpenPhish/PhishTank entries | String equals `'phishing'` $\rightarrow 1$ |
| **`hf_pirocheto`** | `status` | `'legitimate'` | **`0` (Legitimate)** | Matches verified top Alexa/Tranco domains (e.g. `todayshomeowner.com`) | String equals `'legitimate'` $\rightarrow 0$ |
| **`uci_phiusiil`** | `label` | `0` | **`1` (Phishing)** | Inverted UCI encoding: sample inspection confirms malicious paths labeled `0` | $0 \rightarrow 1$ (Inverted) |
| **`uci_phiusiil`** | `label` | `1` | **`0` (Legitimate)** | Inverted UCI encoding: confirmed legitimate domains carry raw value `1` | $1 \rightarrow 0$ (Inverted) |

---

> [!CAUTION]
> **CRITICAL REVERSAL RISK (`uci_phiusiil`):**  
> Notice that the author of the UCI PhiUSIIL dataset assigned `label = 1` for Legitimate and `label = 0` for Phishing.  
> Failing to invert this column would silently invert model predictions, resulting in inverted ROC curves ($AUC \approx 0.0$) and false precision metrics. The harmonizer strictly asserts and maps this inversion.
