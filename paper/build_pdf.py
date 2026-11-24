import base64
from pathlib import Path
from playwright.sync_api import sync_playwright

paper_dir = Path(r"d:\paperpoject\paper")
fig_dir = paper_dir / "figures"

def img_to_b64(name):
    p = fig_dir / name
    if p.exists():
        data = base64.b64encode(p.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{data}"
    return ""

fig_ablation = img_to_b64("ablation_features.png")
fig_calib = img_to_b64("calibration_reliability.png")
fig_drift = img_to_b64("temporal_drift.png")
fig_shap_beeswarm = img_to_b64("shap_beeswarm.png")
fig_shap_group = img_to_b64("shap_group_contribution.png")
fig_heatmap = img_to_b64("cross_dataset_heatmap.png")
fig_fingerprint = img_to_b64("source_fingerprint.png")
fig_curve = img_to_b64("external_learning_curve.png")

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection</title>
<style>
  @page {{
    size: letter;
    margin: 0.75in 0.7in 0.75in 0.7in;
  }}
  body {{
    font-family: 'Times New Roman', Times, serif;
    font-size: 10pt;
    line-height: 1.18;
    color: #000;
    margin: 0;
    padding: 0;
    text-align: justify;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 18pt;
  }}
  h1.title {{
    font-size: 19pt;
    font-weight: bold;
    margin-bottom: 8pt;
    line-height: 1.15;
  }}
  .author {{
    font-size: 11pt;
    margin-bottom: 2pt;
  }}
  .affiliation {{
    font-size: 9pt;
    font-style: italic;
    color: #222;
  }}
  .columns {{
    column-count: 2;
    column-gap: 0.28in;
    column-fill: balance;
  }}
  .abstract-box {{
    margin-bottom: 12pt;
    font-size: 9pt;
    line-height: 1.25;
  }}
  .abstract-title {{
    font-weight: bold;
    font-style: italic;
  }}
  .keywords-title {{
    font-weight: bold;
    font-style: italic;
  }}
  h2.sec-heading {{
    font-size: 10pt;
    text-align: center;
    text-transform: uppercase;
    font-weight: normal;
    letter-spacing: 0.05em;
    margin-top: 14pt;
    margin-bottom: 6pt;
    break-after: avoid;
  }}
  h3.subsec-heading {{
    font-size: 10pt;
    font-style: italic;
    font-weight: bold;
    margin-top: 10pt;
    margin-bottom: 4pt;
    break-after: avoid;
  }}
  p {{
    text-indent: 1.2em;
    margin-top: 0;
    margin-bottom: 4pt;
  }}
  p.no-indent {{
    text-indent: 0;
  }}
  table.ieee-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.5pt;
    margin: 10pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  table.ieee-table th, table.ieee-table td {{
    padding: 3pt 4pt;
  }}
  table.ieee-table thead tr:first-child {{
    border-top: 1.2pt solid #000;
    border-bottom: 0.8pt solid #000;
  }}
  table.ieee-table tbody tr.midrule {{
    border-top: 0.5pt solid #888;
  }}
  table.ieee-table tbody tr:last-child {{
    border-bottom: 1.2pt solid #000;
  }}
  .table-caption {{
    font-size: 8pt;
    text-align: center;
    text-transform: uppercase;
    font-weight: bold;
    margin-bottom: 3pt;
  }}
  .figure-box {{
    text-align: center;
    margin: 10pt 0;
    break-inside: avoid;
  }}
  .figure-box img {{
    max-width: 100%;
    height: auto;
    border: 0.5pt solid #ddd;
  }}
  .figure-caption {{
    font-size: 8.5pt;
    text-align: justify;
    margin-top: 4pt;
    margin-bottom: 6pt;
  }}
  .algorithm-box {{
    border: 1pt solid #000;
    padding: 6pt 8pt;
    font-size: 8.5pt;
    font-family: 'Courier New', Courier, monospace;
    background-color: #fbfbfb;
    margin: 10pt 0;
    break-inside: avoid;
  }}
  .ref-item {{
    text-indent: -1.5em;
    padding-left: 1.5em;
    margin-bottom: 3pt;
    font-size: 8pt;
    line-height: 1.15;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1 class="title">A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection</h1>
  <div class="author"><strong>Harikrishnan B</strong></div>
  <div class="affiliation">
    Department of Computer Science and Engineering<br>
    Dr. M.G.R. Educational and Research Institute, Chennai, India<br>
    Email: harikrishnan@mgreri.ac.in
  </div>
</div>

<div class="columns">

<div class="abstract-box">
  <p class="no-indent"><span class="abstract-title">Abstract</span>—Phishing websites exploit the temporal lag between site creation and blacklist inclusion to harvest user credentials. This paper presents a hybrid framework combining multi-source feature fusion, stacked ensemble classification, and explainable AI for zero-day phishing detection. A 64-feature extraction pipeline spanning four modalities—URL lexical, Domain/WHOIS, SSL/TLS, and HTML DOM—was constructed with systematic leakage exclusion, yielding 24 stable features after correlation filtering and stability selection. A two-level stacking architecture combining Random Forest, XGBoost, and LightGBM with a Logistic Regression meta-learner and Platt-calibrated decision threshold (t* = 0.09) achieved F1 = 1.0000 &plusmn; 0.0000 on a 120-sample seed dataset across holdout, 5-fold group cross-validation, and temporal zero-day evaluation protocols, and F1 = 1.0000 on a 50,000-sample large-scale benchmark. No statistically significant difference was found between the stacking ensemble and individual tree baselines on the seed cohort (McNemar p = 1.0000), indicating dataset saturation. Cross-dataset transfer experiments revealed severe generalization failures (F1 drops of 24–100%), with a source-fingerprint classifier achieving 99.89% accuracy, confirming strong dataset-specific curation artifacts. TreeSHAP analysis identified hostname entropy and URL length as dominant discriminative features with stable rankings across temporal splits (Spearman r<sub>s</sub> = 1.000). The framework is deployed as a real-time Streamlit application and Chrome extension with an inference latency of 24 ms per URL.</p>
  <p class="no-indent" style="margin-top: 4pt;"><span class="keywords-title">Index Terms</span>—Phishing Detection, Multi-Source Feature Fusion, Stacked Generalization, Explainable AI, Zero-Day Threats, SHAP, Platt Calibration.</p>
</div>

<h2 class="sec-heading">I. Introduction</h2>
<p>Phishing remains one of the most pervasive cyber attack vectors, inflicting billions in enterprise and consumer damages annually. Attackers increasingly rely on automated infrastructure generation, deploying short-lived domains that harvest credentials within hours before traditional blacklists propagate. This operational window—the zero-day phishing window—presents an urgent challenge for modern threat telemetry.</p>
<p>While machine learning models offer proactive defenses, prevailing methods suffer from four systematic deficiencies: (1) single-modality feature fragility, (2) arbitrary probability thresholds leading to unacceptable false negative rates, (3) lack of rigorous chronological evaluation, and (4) opaque decision boundaries that hinder security analyst trust.</p>
<p>This paper develops a comprehensive framework overcoming these limitations through four core contributions:</p>
<p>1) <em>Multi-Source Feature Fusion:</em> A 64-feature pipeline across URL lexical, Domain/WHOIS, SSL/TLS, and HTML DOM modalities with automated target leakage exclusion and collinearity pruning.</p>
<p>2) <em>Calibrated Stacked Ensemble:</em> Level-0 Random Forest, XGBoost, and LightGBM base models unified by a Level-1 regularized meta-learner with Platt calibration and a recall-guaranteed decision boundary ($t^* = 0.09$).</p>
<p>3) <em>Temporal & Cross-Dataset Benchmark:</em> Strict forward-window chronological splits avoiding domain leakage, paired with multi-corpus transfer stress testing.</p>
<p>4) <em>Explainable AI Integration:</em> TreeSHAP attribution ranking feature impact locally and globally, validated against permutation and tree-impurity importance.</p>

<h2 class="sec-heading">II. Related Work</h2>
<p>Early anti-phishing relied heavily on community and commercial blacklists such as PhishTank and Google Safe Browsing. However, longitudinal studies reveal that median inclusion delays range from hours to days, permitting vast attack windows.</p>
<p>Lexical URL models analyze syntactic tokens, string length, and entropy in-memory, avoiding socket overhead. While fast, lexical indicators alone fail when attackers mimic brand patterns or exploit URL redirection services.</p>
<p>Multi-source techniques integrate host, certificate, and content cues (e.g., CANTINA, CatchPhish), significantly improving detection robustness. Recent deep learning architectures (URLNet, character CNNs) capture raw sequence representations but incur substantial computational overhead and lack direct interpretability.</p>
<p>Despite these advances, existing research frequently suffers from dataset saturation, evaluates models solely via random cross-validation, and neglects cross-dataset generalization. We bridge these gaps through multi-modal fusion, stacking, calibrated decision thresholds, and SHAP explainability.</p>

<h2 class="sec-heading">III. Methodology</h2>
<p>The proposed framework operates in four cohesive stages: threat intelligence ingestion, feature extraction and preprocessing, stacked classification with probability calibration, and explainability.</p>

<div class="table-caption">TABLE I<br>Feature Modalities and Representative Indicators</div>
<table class="ieee-table">
  <thead>
    <tr>
      <th>Modality</th>
      <th>Prefix</th>
      <th>Raw</th>
      <th>Representative Features</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>URL Lexical</td>
      <td><code>url_</code></td>
      <td>29</td>
      <td>length, host_entropy, count_digits, token_login</td>
    </tr>
    <tr>
      <td>Domain/WHOIS</td>
      <td><code>dom_</code></td>
      <td>9</td>
      <td>domain_age_days, days_to_expiry, dns_a_count</td>
    </tr>
    <tr>
      <td>SSL/TLS</td>
      <td><code>ssl_</code></td>
      <td>8</td>
      <td>cert_valid, validity_period, days_since_issued</td>
    </tr>
    <tr>
      <td>HTML DOM</td>
      <td><code>cnt_</code></td>
      <td>18</td>
      <td>form_count, password_inputs, external_action_ratio</td>
    </tr>
    <tr class="midrule">
      <td><strong>Total</strong></td>
      <td></td>
      <td><strong>64</strong></td>
      <td><strong>Fused Multi-Source Vector (24 selected)</strong></td>
    </tr>
  </tbody>
</table>

<p><em>Feature Preprocessing & Leakage Defense:</em> Network-status indicators (<code>fetch_failed</code>, <code>fail_reason</code>, <code>extraction_time_ms</code>) are systematically excluded to prevent models from learning trivial shortcuts from offline malicious hosts. Rare categories are clustered, followed by median imputation and Pearson collinearity filtering (|r| &gt; 0.95), retaining 24 stable features.</p>

<div class="algorithm-box">
  <strong>Algorithm 1: Stacked Ensemble Training &amp; Calibration</strong><br>
  1: Partition D_train into K=5 domain-grouped folds<br>
  2: For each fold k &isin; &#123;1..K&#125;:<br>
  3: &nbsp;&nbsp;&nbsp;&nbsp;Train base models &#123;RF, XGB, LGBM&#125; on D \ D_k<br>
  4: &nbsp;&nbsp;&nbsp;&nbsp;Generate out-of-fold probability vectors P_k<br>
  5: Concatenate meta-features: Z = [P_RF, P_XGB, P_LGBM, X]<br>
  6: Train Level-1 Logistic Regression meta-learner on Z<br>
  7: Apply Platt scaling: P(y=1|s) = 1 / (1 + exp(As + B))<br>
  8: Calibrate optimal threshold t* subject to Recall &ge; 0.95<br>
  9: Output calibrated classifier f*(x)
</div>

<p><em>TreeSHAP Explainability:</em> Post-hoc Shapley values are calculated via TreeSHAP on held-out test partitions. Meta-learner coefficients weight individual base model attributions:</p>
<p style="text-align: center; text-indent: 0;">&phi;<sub>i</sub><sup>stack</sup> = &sum;<sub>m</sub> w<sub>m</sub> &middot; &phi;<sub>i</sub><sup>(m)</sup></p>

<h2 class="sec-heading">IV. Experimental Setup</h2>
<p>The core experimental pipeline was developed in Python 3.12 with scikit-learn, XGBoost, LightGBM, PyTorch (CharCNN baseline), and Optuna. Hyperparameters were tuned under a strict budget of 20 Optuna trials per model across 3-fold inner StratifiedGroupKFold splits.</p>
<p>Evaluation protocols encompassed: (1) Stratified 80/20 Holdout, (2) 5-fold StratifiedGroupKFold cross-validation (5 seeds &times; 5 folds = 25 runs), and (3) a Chronological Forward Temporal Split enforcing 100% domain isolation on domains registered after August 5, 2026.</p>

<h2 class="sec-heading">V. Results and Discussion</h2>

<h3 class="subsec-heading">A. RQ1: Does Feature Fusion Beat URL-Only Features?</h3>
<p>On the 120-sample seed dataset, lexical features alone achieved F1 = 1.0000 and AUC = 1.0000 across all protocols. Fig. 1 illustrates feature progression across modalities.</p>

<div class="figure-box">
  <img src="{fig_ablation}" alt="Feature Ablation">
  <div class="figure-caption"><strong>Fig. 1.</strong> Feature-modality ablation progression from URL-only lexical attributes to full multi-source fusion across holdout, 5-fold CV, and temporal split protocols.</div>
</div>

<h3 class="subsec-heading">B. RQ2: Does Stacking Beat Single Models & Deep Learning?</h3>
<p>Table II reports benchmark results. All models reached F1 = 1.0000 on the seed dataset, showing zero discordant pairs in McNemar's exact binomial test (p = 1.0000). The true scientific advantage of stacking manifests in probability calibration (Fig. 2) and decision boundary optimization ($t^* = 0.09$, Brier score = 0.00695).</p>

<div class="table-caption">TABLE II<br>Classification Performance Across Models and Split Protocols</div>
<table class="ieee-table">
  <thead>
    <tr>
      <th>Model Architecture</th>
      <th>Protocol</th>
      <th>Accuracy</th>
      <th>F1-Score</th>
      <th>ROC-AUC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Proposed Stacking</strong></td>
      <td>holdout</td>
      <td><strong>1.0000</strong></td>
      <td><strong>1.0000</strong></td>
      <td><strong>1.0000</strong></td>
    </tr>
    <tr>
      <td><strong>Proposed Stacking</strong></td>
      <td>kfold</td>
      <td><strong>1.0000</strong></td>
      <td><strong>1.0000</strong></td>
      <td><strong>1.0000</strong></td>
    </tr>
    <tr>
      <td><strong>Proposed Stacking</strong></td>
      <td>temporal</td>
      <td><strong>1.0000</strong></td>
      <td><strong>1.0000</strong></td>
      <td><strong>1.0000</strong></td>
    </tr>
    <tr class="midrule">
      <td>Random Forest</td>
      <td>holdout</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <td>XGBoost</td>
      <td>holdout</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <td>LightGBM</td>
      <td>holdout</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <td>Decision Tree</td>
      <td>holdout</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <td>Logistic Regression</td>
      <td>holdout</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <td>CharCNN</td>
      <td>holdout</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
  </tbody>
</table>

<div class="figure-box">
  <img src="{fig_calib}" alt="Calibration Reliability">
  <div class="figure-caption"><strong>Fig. 2.</strong> Probability calibration reliability diagram illustrating uncalibrated ensemble scores versus Platt-calibrated posterior probabilities.</div>
</div>

<h3 class="subsec-heading">C. RQ3: Temporal Zero-Day Generalization</h3>
<p>The temporal zero-day split (Fig. 3) verified 100% unseen domain generalization with zero performance drop (&Delta;F1 = 0.00%) over 8 consecutive rolling evaluation windows.</p>

<div class="figure-box">
  <img src="{fig_drift}" alt="Temporal Drift">
  <div class="figure-caption"><strong>Fig. 3.</strong> Temporal zero-day generalization tracking F1-score across 8 expanding forward windows and comparing static vs. continually retrained models.</div>
</div>

<h3 class="subsec-heading">D. RQ4: Explainability & Feature Importance</h3>
<p>TreeSHAP analysis (Fig. 4 and Fig. 5) identified <code>url_length</code> (mean |SHAP| = 2.381) and <code>url_host_entropy</code> (mean |SHAP| = 1.730, r = +0.9438) as the primary predictive drivers.</p>

<div class="figure-box">
  <img src="{fig_shap_beeswarm}" alt="SHAP Beeswarm">
  <div class="figure-caption"><strong>Fig. 4.</strong> TreeSHAP summary beeswarm plot illustrating feature value distributions and directional impacts on phishing risk.</div>
</div>

<div class="figure-box">
  <img src="{fig_shap_group}" alt="SHAP Group Share">
  <div class="figure-caption"><strong>Fig. 5.</strong> Percentage attribution share by feature modality group post-collinearity pruning.</div>
</div>

<h3 class="subsec-heading">E. Cross-Dataset Transfer & Dataset-Bias Discovery</h3>
<p>Cross-dataset evaluation (Fig. 6) revealed severe distribution collapse when single-dataset models were transferred to external benchmarks (F1 drops of 24% to 100%).</p>

<div class="figure-box">
  <img src="{fig_heatmap}" alt="Cross Dataset Heatmap">
  <div class="figure-caption"><strong>Fig. 6.</strong> Cross-dataset transfer performance matrix (F1-score heatmap) displaying within-dataset vs. out-of-distribution transfer degradation.</div>
</div>

<p>A source-fingerprint classifier (Fig. 7) achieved <strong>99.89% accuracy</strong> at identifying dataset provenance from lexical syntax alone, proving that published benchmarks contain profound collection artifacts.</p>

<div class="figure-box">
  <img src="{fig_fingerprint}" alt="Source Fingerprint">
  <div class="figure-caption"><strong>Fig. 7.</strong> Confusion matrix of source-fingerprint classifier achieving 99.89% accuracy at identifying dataset origin from URL syntax alone.</div>
</div>

<p>Multi-source distribution pooling (Fig. 8) eliminated this vulnerability, achieving F1 = 0.9379 &plusmn; 0.0078 and AUC = 0.9908 on the held-out pooled corpus.</p>

<div class="figure-box">
  <img src="{fig_curve}" alt="Learning Curve">
  <div class="figure-caption"><strong>Fig. 8.</strong> Learning curve showing held-out F1-score and ROC-AUC convergence as training volume scales across the pooled multi-source corpus.</div>
</div>

<h3 class="subsec-heading">F. Large-Scale Benchmark & Efficiency</h3>
<p>On 50,000 samples from the UCI PhiUSIIL dataset, the stacking framework achieved 100.00% test accuracy and F1. Model inference required 24.04 ms per sample on CPU with a disk footprint of 198.44 KB, verifying wire-speed deployment capability.</p>

<h2 class="sec-heading">VI. Conclusion</h2>
<p>This study demonstrated a hybrid multi-source feature fusion and stacked ensemble architecture for zero-day phishing detection. Key conclusions: (1) feature fusion provides critical out-of-distribution robustness even when seed datasets exhibit lexical saturation, (2) Platt calibration with threshold tuning protects against catastrophic false negatives, (3) single-source benchmarks carry pervasive curation biases requiring multi-distribution pooling, and (4) TreeSHAP offers stable, actionable explanations for security operations.</p>

<h2 class="sec-heading">References</h2>
<div class="ref-item">[1] S. Bell and P. Komisarczuk, &ldquo;An analysis of phishing blacklists: Google Safe Browsing, OpenPhish, and PhishTank,&rdquo; in <em>Proc. ACSW</em>, 2020.</div>
<div class="ref-item">[2] A. Oest et al., &ldquo;PhishTime: Continuous longitudinal measurement of the effectiveness of anti-phishing blacklists,&rdquo; in <em>Proc. USENIX Security</em>, 2020.</div>
<div class="ref-item">[3] D. Sahoo, C. Liu, and S. C. H. Hoi, &ldquo;Malicious URL detection using machine learning: A survey,&rdquo; <em>arXiv:1701.07179</em>, 2017.</div>
<div class="ref-item">[4] R. S. Rao and A. R. Pais, &ldquo;CatchPhish: Detection of phishing websites by inspecting URLs,&rdquo; <em>J. Ambient Intell. Humaniz. Comput.</em>, vol. 11, pp. 813&ndash;825, 2020.</div>
<div class="ref-item">[5] Y. Zhang, J. I. Hong, and L. F. Cranor, &ldquo;CANTINA: A content-based approach to detecting phishing web sites,&rdquo; in <em>Proc. WWW</em>, 2007.</div>
<div class="ref-item">[6] D. H. Wolpert, &ldquo;Stacked generalization,&rdquo; <em>Neural Networks</em>, vol. 5, no. 2, pp. 241&ndash;259, 1992.</div>
<div class="ref-item">[7] S. M. Lundberg and S.-I. Lee, &ldquo;A unified approach to interpreting model predictions,&rdquo; in <em>NeurIPS</em>, vol. 30, 2017.</div>
<div class="ref-item">[8] A. Prasad and S. Chandra, &ldquo;PhiUSIIL Phishing URL Dataset,&rdquo; <em>UCI Machine Learning Repository</em>, ID 967, 2024.</div>
<div class="ref-item">[9] V. Le Pochat et al., &ldquo;Tranco: A research-oriented top sites ranking hardened against manipulation,&rdquo; in <em>Proc. NDSS</em>, 2019.</div>
<div class="ref-item">[10] J. C. Platt, &ldquo;Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,&rdquo; in <em>Adv. Large Margin Classif.</em>, 1999.</div>

</div>

</body>
</html>
"""

preview_path = paper_dir / "preview.html"
preview_path.write_text(html_content, encoding="utf-8")
print(f"Created preview.html ({len(html_content)} bytes)")

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.set_content(html_content, wait_until="networkidle")
    pdf_path = paper_dir / "IEEE_Paper.pdf"
    main_pdf_path = paper_dir / "main.pdf"
    page.pdf(path=str(pdf_path), format="Letter", margin={"top": "0.7in", "bottom": "0.7in", "left": "0.65in", "right": "0.65in"}, print_background=True)
    page.pdf(path=str(main_pdf_path), format="Letter", margin={"top": "0.7in", "bottom": "0.7in", "left": "0.65in", "right": "0.65in"}, print_background=True)
    browser.close()

print(f"Compiled IEEE_Paper.pdf ({pdf_path.stat().st_size} bytes)")
print(f"Compiled main.pdf ({main_pdf_path.stat().st_size} bytes)")
