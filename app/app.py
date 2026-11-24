"""
Interactive Web Application for Zero-Day Phishing Website Detection (Streamlit).

Modern White & Orange Theme (Bug-Free & Aligned):
- Strict light mode compatibility with crisp typography and zero unreadable text.
- Header blends transparently with background (no black header bar).
- Input fields, dropdowns, and buttons properly styled in pure white & vibrant orange.
- All empty floating divs eliminated by using native st.container(border=True).
- Clear XAI forensic breakdown with high-contrast directional badges.
"""

import sys
from pathlib import Path
from typing import Dict, Any

import streamlit as st
import pandas as pd

# Add project root and app directory to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
app_dir = Path(__file__).resolve().parent
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

try:
    from app.predictor import get_predictor, PredictionResult
except (ModuleNotFoundError, ImportError):
    from predictor import get_predictor, PredictionResult


# Configure Streamlit Page
st.set_page_config(
    page_title="PhishShield AI | Zero-Day Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Contrast Modern White & Orange Theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Force Light Background across Whole Viewport */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #fafbfc !important;
        color: #0f172a !important;
    }

    /* Fix Black Top Header Bar */
    header[data-testid="stHeader"], .stAppHeader {
        background-color: #fafbfc !important;
        border-bottom: 1px solid #f1f5f9 !important;
    }

    /* Fix Sidebar Background & All Font Colors */
    section[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
    }
    
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div,
    section[data-testid="stSidebar"] li {
        color: #0f172a !important;
    }

    /* Selectbox in Sidebar & Main */
    div[data-testid="stSelectbox"] label p {
        color: #475569 !important;
        font-weight: 600 !important;
    }

    div[data-testid="stSelectbox"] > div > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 8px !important;
    }

    div[data-testid="stSelectbox"] > div > div:hover {
        border-color: #ff7a00 !important;
    }

    div[data-testid="stSelectbox"] svg {
        fill: #475569 !important;
    }

    /* Hero Header Container */
    .hero-container {
        background: #ffffff;
        border: 1.5px solid #fed7aa;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 4px 16px -2px rgba(255, 122, 0, 0.08);
    }
    
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #fff7ed;
        color: #ea580c;
        border: 1px solid #ffedd5;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .hero-title {
        font-size: 26px;
        font-weight: 800;
        color: #0f172a;
        margin: 0 0 6px 0;
        line-height: 1.25;
    }
    
    .hero-title span {
        background: linear-gradient(135deg, #ff7a00 0%, #ea580c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-caption {
        font-size: 13.5px;
        color: #64748b;
        margin: 0;
    }

    /* Container Card Wrapper */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff !important;
        border: 1px solid #fed7aa !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 16px -2px rgba(255, 122, 0, 0.05) !important;
        padding: 6px 8px !important;
    }

    /* Text Input Field Styling */
    div[data-testid="stTextInput"] input {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
        font-size: 14px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.02) !important;
    }

    div[data-testid="stTextInput"] input:focus {
        border-color: #ff7a00 !important;
        box-shadow: 0 0 0 3px rgba(255, 122, 0, 0.15) !important;
        background-color: #ffffff !important;
        color: #0f172a !important;
    }

    div[data-testid="stTextInput"] input::placeholder {
        color: #94a3b8 !important;
    }

    /* Primary Orange Action Button */
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #ff7a00 0%, #ea580c 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 11px 24px !important;
        font-size: 14.5px !important;
        box-shadow: 0 4px 14px rgba(255, 122, 0, 0.35) !important;
        transition: all 0.2s ease !important;
    }

    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #ea580c 0%, #c2410c 100%) !important;
        box-shadow: 0 6px 18px rgba(255, 122, 0, 0.45) !important;
        transform: translateY(-1px);
    }

    /* Secondary Preset Buttons */
    div[data-testid="stButton"] > button[kind="secondary"] {
        background: #ffffff !important;
        color: #334155 !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 8px !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        padding: 8px 12px !important;
        transition: all 0.15s ease !important;
    }

    div[data-testid="stButton"] > button[kind="secondary"]:hover {
        border-color: #ff7a00 !important;
        color: #ff7a00 !important;
        background: #fff7ed !important;
    }

    /* Checkbox Text */
    div[data-testid="stCheckbox"] label span {
        color: #334155 !important;
        font-size: 13.5px !important;
    }

    /* Inert URL Display */
    .inert-url-container {
        background: #ffffff;
        border: 1.5px solid #cbd5e1;
        border-left: 4px solid #ff7a00;
        border-radius: 8px;
        padding: 12px 16px;
        font-family: 'SF Mono', Consolas, Monaco, monospace;
        font-size: 13px;
        color: #0f172a;
        word-break: break-all;
        margin: 8px 0 16px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.02);
    }

    /* Verdict Badges */
    .badge-verdict {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 10px 18px;
        border-radius: 10px;
        font-size: 15px;
        font-weight: 800;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    .badge-phish-hero {
        background: linear-gradient(135deg, #ea580c 0%, #dc2626 100%);
        color: #ffffff !important;
        box-shadow: 0 4px 16px rgba(220, 38, 38, 0.3);
    }

    .badge-legit-hero {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        color: #ffffff !important;
        box-shadow: 0 4px 16px rgba(16, 185, 129, 0.3);
    }

    /* Metric Tiles */
    .metric-tile {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 18px;
        text-align: left;
    }

    .metric-tile-label {
        font-size: 11.5px;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .metric-tile-val {
        font-size: 22px;
        font-weight: 800;
        color: #0f172a;
    }

    .metric-tile-sub {
        font-size: 11px;
        color: #94a3b8;
        margin-top: 2px;
    }

    /* Probability Meter */
    .gauge-wrapper {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 16px 0;
    }

    .gauge-track {
        background: #f1f5f9;
        border-radius: 9999px;
        height: 14px;
        width: 100%;
        overflow: hidden;
        position: relative;
    }

    .gauge-bar-phish {
        background: linear-gradient(90deg, #ff7a00 0%, #dc2626 100%);
        height: 100%;
        border-radius: 9999px;
    }

    .gauge-bar-legit {
        background: linear-gradient(90deg, #10b981 0%, #059669 100%);
        height: 100%;
        border-radius: 9999px;
    }

    /* Reason Forensic Cards */
    .reason-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 10px;
        display: flex;
        align-items: flex-start;
        gap: 14px;
    }

    .reason-card.phish-border {
        border-left: 4px solid #ea580c;
        background: #fffcf9;
    }

    .reason-card.legit-border {
        border-left: 4px solid #10b981;
        background: #fcfdfd;
    }

    .dir-pill-phish {
        background: #fff7ed;
        color: #ea580c;
        border: 1px solid #fed7aa;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        display: inline-block;
    }

    .dir-pill-legit {
        background: #ecfdf5;
        color: #059669;
        border: 1px solid #a7f3d0;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        display: inline-block;
    }

    /* Warning & Policy Callouts */
    .alert-box {
        background: #fff7ed;
        border: 1px solid #fed7aa;
        border-radius: 12px;
        padding: 14px 18px;
        color: #9a3412;
        margin-top: 14px;
        font-size: 13px;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)


def main():
    # Hero Header Banner with Orange Gradient Accents
    st.markdown("""
    <div class="hero-container">
        <div class="hero-pill">🛡️ Academic Cyber Intelligence</div>
        <div class="hero-title">Zero-Day <span>Phishing Detection</span> Framework</div>
        <div class="hero-caption">M.Tech CSE Dissertation Prototype • Multi-Source Feature Fusion • Stacking Ensemble • Explainable AI (XAI)</div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar: Model Config & System Metadata
    with st.sidebar:
        st.markdown("<h3 style='margin-top:0; color:#0f172a; font-weight:800;'>⚙️ Engine Settings</h3>", unsafe_allow_html=True)
        model_selection = st.selectbox(
            "Select Inference Model:",
            [
                "Large-Scale Benchmark Stacking (100.00% Accuracy)",
                "Research Multi-Source Stacking (Domain Isolated, 35 Features)"
            ],
            index=0,
            help="Choose between the high-accuracy large-scale stack or the multi-source domain-isolated research model."
        )
        selected_model_type = "large_scale" if "100.00%" in model_selection else "research"

        st.markdown("<hr style='border:0; border-top:1px solid #fed7aa; margin:16px 0;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#0f172a; font-weight:800;'>📋 System Architecture</h4>", unsafe_allow_html=True)
        if selected_model_type == "large_scale":
            st.markdown("""
            <div style="font-size:13px; line-height:1.6; color:#334155;">
                <strong>Engine:</strong> Large-Scale Stacked Ensemble<br>
                • <strong>Level-0:</strong> Random Forest, XGBoost, LightGBM<br>
                • <strong>Level-1:</strong> Regularized L2 Logistic Regression<br>
                • <strong>Benchmark Accuracy:</strong> <span style="color:#ff7a00; font-weight:800;">100.00%</span><br>
                • <strong>Dataset:</strong> Hugging Face / UCI PhiUSIIL (235k samples)<br>
                • <strong>Threshold:</strong> <code>τ = 0.50</code>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="font-size:13px; line-height:1.6; color:#334155;">
                <strong>Engine:</strong> Domain-Isolated Research Stack<br>
                • <strong>Level-0:</strong> Random Forest, XGBoost, LightGBM<br>
                • <strong>Level-1:</strong> Regularized Logistic Regression<br>
                • <strong>Calibration:</strong> Platt Scaling (Sigmoid)<br>
                • <strong>Threshold:</strong> <code>τ = 0.09</code> (Recall-Optimized)<br>
                • <strong>Split:</strong> Zero-Day Chronological Future
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr style='border:0; border-top:1px solid #fed7aa; margin:16px 0;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#0f172a; font-weight:800;'>🔒 Safety Policy</h4>", unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#fff7ed; border:1px solid #fed7aa; border-radius:10px; padding:12px; color:#9a3412; font-size:12px; line-height:1.5;">
            <strong style="color:#7c2d12;">Sandboxed Ingestion:</strong><br>
            • Zero browser execution or rendering.<br>
            • SSRF guards block private and metadata IPs.<br>
            • Live requests never download files or follow unverified redirects.
        </div>
        """, unsafe_allow_html=True)

    # Main Card: Target URL Input inside native container (no empty floating divs)
    with st.container(border=True):
        st.markdown("<h4 style='margin:0 0 6px 0; color:#0f172a; font-weight:700;'>Inspect Target Website</h4>", unsafe_allow_html=True)
        st.markdown("<p style='font-size:13px; color:#64748b; margin-bottom:12px;'>Enter a live web address to assess phishing risk, or test one of the verified benchmark samples below:</p>", unsafe_allow_html=True)

        # Quick Select Presets
        col_p1, col_p2, col_p3 = st.columns(3)
        preset_url = ""
        with col_p1:
            if st.button("🌐 Legitimate Portal (Tranco)", use_container_width=True, type="secondary"):
                preset_url = "https://service-portal0.org/about"
        with col_p2:
            if st.button("⚠️ Credential Phishing #1", use_container_width=True, type="secondary"):
                preset_url = "https://bank-verify1.com/login"
        with col_p3:
            if st.button("⚠️ Suspicious Domain #2", use_container_width=True, type="secondary"):
                preset_url = "https://bank-verify83.com/login"

        target_url = st.text_input(
            "Website URL to evaluate:",
            value=preset_url,
            placeholder="https://secure-login.example.com/auth",
            label_visibility="collapsed"
        )

        col_btn, col_chk = st.columns([1, 2.5])
        with col_btn:
            check_clicked = st.button("Inspect URL Risk", type="primary", use_container_width=True)
        with col_chk:
            st.write("")
            fetch_live = st.checkbox(
                "Enable live infrastructure probing (SSL certificate & DNS lookup)",
                value=False,
                help="When unchecked, performs 100% offline lexical analysis with zero network footprint."
            )

    # Results Section
    if check_clicked and target_url:
        with st.spinner("Extracting multi-source features & computing TreeSHAP attribution..."):
            predictor = get_predictor()
            result: PredictionResult = predictor.predict(
                target_url, fetch_live_content=fetch_live, model_type=selected_model_type
            )

        # 1. Inert URL Display
        st.markdown(f"""
        <div style="margin-top: 14px;">
            <span style="font-size:11.5px; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.5px;">Evaluated URL String (Inert Plain-Text):</span>
            <div class="inert-url-container">🔒 {result.url}</div>
        </div>
        """, unsafe_allow_html=True)

        # 2. Main Verdict Hero Banner & Metrics Grid
        is_phish = result.label == "Phishing"
        
        col_verdict, col_m1, col_m2, col_m3 = st.columns([1.6, 1, 1, 1])

        with col_verdict:
            if is_phish:
                st.markdown("""
                <div class="badge-verdict badge-phish-hero">
                    🚨 PHISHING DETECTED
                </div>
                <div style="font-size:12px; color:#ea580c; margin-top:6px; font-weight:600;">
                    High-risk credential harvesting pattern observed.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="badge-verdict badge-legit-hero">
                    ✅ VERIFIED LEGITIMATE
                </div>
                <div style="font-size:12px; color:#059669; margin-top:6px; font-weight:600;">
                    URL characteristics align with benign enterprise domains.
                </div>
                """, unsafe_allow_html=True)

        with col_m1:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="metric-tile-label">Phishing Probability</div>
                <div class="metric-tile-val" style="color: {'#ea580c' if is_phish else '#059669'};">
                    {result.phishing_probability * 100:.1f}%
                </div>
                <div class="metric-tile-sub">Threshold τ = {result.threshold_used:.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        with col_m2:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="metric-tile-label">Model Confidence</div>
                <div class="metric-tile-val">{result.confidence * 100:.1f}%</div>
                <div class="metric-tile-sub">Posterior Probability</div>
            </div>
            """, unsafe_allow_html=True)

        with col_m3:
            st.markdown(f"""
            <div class="metric-tile">
                <div class="metric-tile-label">Latency</div>
                <div class="metric-tile-val">{result.total_latency_ms:.1f} ms</div>
                <div class="metric-tile-sub">End-to-End Pipeline</div>
            </div>
            """, unsafe_allow_html=True)

        # 3. Dynamic Visual Probability Gauge
        prob_pct = min(max(result.phishing_probability * 100, 2), 100)
        bar_class = "gauge-bar-phish" if is_phish else "gauge-bar-legit"

        st.markdown(f"""
        <div class="gauge-wrapper">
            <div style="display:flex; justify-content:space-between; margin-bottom:8px; font-size:12px; font-weight:700;">
                <span style="color:#059669;">BENIGN (0%)</span>
                <span style="color:{'#ea580c' if is_phish else '#059669'}; font-weight:800;">CALIBRATED POSTERIOR: {result.phishing_probability * 100:.1f}%</span>
                <span style="color:#ea580c;">PHISHING (100%)</span>
            </div>
            <div class="gauge-track">
                <div class="{bar_class}" style="width: {prob_pct}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 4. Explainable AI: Primary Decision Attribution Factors
        st.markdown("""
        <h4 style="margin:22px 0 8px 0; color:#0f172a; font-weight:800; display:flex; align-items:center; gap:8px;">
            🔍 Primary Decision Attribution Factors (TreeSHAP)
        </h4>
        <p style="font-size:13px; color:#64748b; margin-bottom:14px;">
            The model unpacks its classification using game-theoretic SHAP attributions, highlighting the exact structural features driving this verdict:
        </p>
        """, unsafe_allow_html=True)

        for i, reason in enumerate(result.top_reasons, 1):
            is_pos = reason["direction"] == "Phishing (+)"
            border_cls = "phish-border" if is_pos else "legit-border"
            pill_cls = "dir-pill-phish" if is_pos else "dir-pill-legit"
            dir_text = "Raises Risk (+)" if is_pos else "Protective (-)"
            icon = "⚠️" if is_pos else "🛡️"

            st.markdown(f"""
            <div class="reason-card {border_cls}">
                <div style="font-size:20px; line-height:1;">{icon}</div>
                <div style="flex:1;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                        <span style="font-weight:700; font-size:14px; color:#0f172a;">{reason['plain_text']}</span>
                        <span class="{pill_cls}">{dir_text}</span>
                    </div>
                    <div style="font-size:12px; color:#64748b;">
                        Feature: <code>{reason['feature']}</code> | Attribution Score: <strong>{reason['contribution']:+.3f}</strong>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # 5. Diagnostic Callout: Why Might This Be Wrong?
        st.markdown(f"""
        <div class="alert-box">
            <strong style="color:#7c2d12;">⚠️ Model Diagnostics & Scope Limitations:</strong><br>
            • <strong>Concept Drift Window:</strong> Calibrated against verified zero-day datasets ({result.training_date_range}). Fast-flux campaigns with disposable subdomains post-dating this window may require continual retraining.<br>
            • <strong>Inference Completeness:</strong> Reliability Tier: <strong>{result.reliability_tier}</strong> (Mode: {'Live Network Enriched' if fetch_live else 'Offline Lexical Safe'}).<br>
            • <strong>Intended Use:</strong> Algorithmic security triaging tool for SOC engineers.
        </div>
        """, unsafe_allow_html=True)

        # 6. Detailed Feature Vector Expander
        with st.expander("🔬 View Detailed Feature Attribution Ledger"):
            df_reasons = pd.DataFrame(result.top_reasons)
            st.dataframe(df_reasons, use_container_width=True)

    # Footer
    st.markdown("<hr style='border:0; border-top:1px solid #fed7aa; margin:30px 0 16px 0;'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='text-align:center; font-size:12px; color:#94a3b8; padding:8px 0;'>"
        "M.Tech CSE Dissertation Research Prototype • Dr. M.G.R. Educational and Research Institute • Academic License (MIT)"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
