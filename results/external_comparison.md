# Cross-Dataset Generalization Benchmark Matrix (E1 – E4)

Empirical evaluation of model transferability across three independent public benchmark distributions:
- `mtech_paper`: Our verified research dataset.
- `hf_pirocheto`: Hannousse & Yahiouche benchmark (Hugging Face).
- `uci_phiusiil`: Prasad & Chandra PhiUSIIL benchmark (UCI ML Repository).

| Train Dataset | Test Dataset | Protocol / Type | Accuracy | F1-Score (Mean ± Std) | ROC-AUC (Mean ± Std) |
|:---|:---|:---:|:---:|:---:|:---:|
| **mtech_paper** | **mtech_paper** | Within-Dataset (E1) | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| **mtech_paper** | **hf_pirocheto** | Cross-Dataset (E2) | 0.4125 | 0.2087 ± 0.0000 | 0.4609 ± 0.0077 |
| **mtech_paper** | **uci_phiusiil** | Cross-Dataset (E2) | 0.5325 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| **hf_pirocheto** | **mtech_paper** | Cross-Dataset (E2) | 0.5000 | 0.6667 ± 0.0000 | 0.9987 ± 0.0027 |
| **hf_pirocheto** | **hf_pirocheto** | Within-Dataset (E1) | 0.9740 | 0.9726 ± 0.0037 | 0.9983 ± 0.0004 |
| **hf_pirocheto** | **uci_phiusiil** | Cross-Dataset (E2) | 0.4690 | 0.6378 ± 0.0013 | 1.0000 ± 0.0000 |
| **uci_phiusiil** | **mtech_paper** | Cross-Dataset (E2) | 0.5000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 |
| **uci_phiusiil** | **hf_pirocheto** | Cross-Dataset (E2) | 0.5715 | 0.5905 ± 0.0015 | 0.5534 ± 0.0036 |
| **uci_phiusiil** | **uci_phiusiil** | Within-Dataset (E1) | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| **Pooled (All 3)** | **Pooled (Held-Out 20%)** | Pooled Training (E3) | 0.9379 | 0.9379 ± 0.0078 | 0.9908 ± 0.0006 |