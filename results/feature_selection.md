# Stable Feature Selection Audit Report

**Selection Strategy:** 5-Fold Cross-Validation Mutual Information + Random Forest Importance  
**Consensus Rule:** Selected in $\ge 4$ of 5 folds  
**Selected Features Count:** 24 / 52  

---

## 1. Selected Features Summary by Modality

| Modality | Group Prefix | Selected Count | Key Retained Indicators |
|:---|:---:|:---:|:---|
| URL Lexical | `url_` | 0 | None |
| Host & DNS | `dom_` | 0 | None |
| SSL/TLS | `ssl_` | 0 | None |
| HTML DOM Content | `cnt_` | 0 | None |

---

## 2. Top Ranked Features (Consensus Ranking)

| Rank | Feature Name | Group | Mean Mutual Info | Mean RF Importance | Fold Frequency | Retained? |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 1 | `feat_50` | `other` | 0.69838 | 0.13858 | 5/5 | **Yes** |
| 2 | `feat_23` | `other` | 0.69838 | 0.13731 | 5/5 | **Yes** |
| 3 | `feat_28` | `other` | 0.69434 | 0.11547 | 5/5 | **Yes** |
| 4 | `feat_30` | `other` | 0.66089 | 0.11373 | 5/5 | **Yes** |
| 5 | `feat_39` | `other` | 0.69838 | 0.11202 | 5/5 | **Yes** |
| 6 | `feat_29` | `other` | 0.69838 | 0.08734 | 5/5 | **Yes** |
| 7 | `feat_35` | `other` | 0.63211 | 0.08664 | 5/5 | **Yes** |
| 8 | `feat_40` | `other` | 0.67624 | 0.06621 | 5/5 | **Yes** |
| 9 | `feat_44` | `other` | 0.36385 | 0.01483 | 5/5 | **Yes** |
| 10 | `feat_18` | `other` | 0.21075 | 0.00938 | 5/5 | **Yes** |
| 11 | `feat_13` | `other` | 0.15841 | 0.00889 | 5/5 | **Yes** |
| 12 | `feat_33` | `other` | 0.18312 | 0.00647 | 5/5 | **Yes** |
| 13 | `feat_53` | `other` | 0.13755 | 0.00541 | 5/5 | **Yes** |
| 14 | `feat_48` | `other` | 0.14698 | 0.00257 | 5/5 | **Yes** |
| 15 | `feat_21` | `other` | 0.07278 | 0.0016 | 5/5 | **Yes** |
| 16 | `feat_41` | `other` | 0.0929 | 0.00041 | 5/5 | **Yes** |
| 17 | `feat_27` | `other` | 0.09015 | 0.00016 | 5/5 | **Yes** |
| 18 | `feat_19` | `other` | 0.15849 | 0.0 | 5/5 | **Yes** |
| 19 | `feat_45` | `other` | 0.69838 | 0.10878 | 4/5 | **Yes** |
| 20 | `feat_32` | `other` | 0.09403 | 0.00172 | 4/5 | **Yes** |
| 21 | `feat_60` | `other` | 0.06814 | 0.0009 | 4/5 | **Yes** |
| 22 | `feat_7` | `other` | 0.05184 | 0.00031 | 4/5 | **Yes** |
| 23 | `feat_10` | `other` | 0.04364 | 0.0 | 4/5 | **Yes** |
| 24 | `feat_49` | `other` | 0.05616 | 0.0 | 4/5 | **Yes** |
| 25 | `feat_0` | `other` | 0.03056 | 0.00046 | 3/5 | **No** |
| 26 | `feat_16` | `other` | 0.05647 | 0.00025 | 3/5 | **No** |
| 27 | `feat_37` | `other` | 0.04001 | 0.0 | 3/5 | **No** |
| 28 | `feat_55` | `other` | 0.07182 | 0.0 | 3/5 | **No** |
| 29 | `feat_59` | `other` | 0.05637 | 0.0 | 3/5 | **No** |
| 30 | `feat_15` | `other` | 0.04591 | 0.00049 | 2/5 | **No** |