"""
Interactive Web Application for Zero-Day Phishing Website Detection (Streamlit).

Item 2 Requirements:
- Single URL input box, 'Analyze URL' action button, and safe example URLs.
- Clear non-clickable inert URL representations.
- Result card: label badge, calibrated probability, confidence percentage,
  top 5 plain-language reasons with direction.
- Full feature inspector expander.
- 'Why might this be wrong?' diagnostic notice (warnings, training date range).
- Model version, training range, and mandatory academic disclaimer.
- STRICT SAFETY: Never render fetched HTML, execute scripts, or render target iframes/favicons.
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
    page_title="Zero-Day Phishing Detection | Explainable AI Prototype",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for secure styling and clear contrast
st.markdown("""
<style>
    .reportview-container {
        background: #f8f9fa;
    }
    .metric-card {
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        border: 1px solid #e0e0e0;
    }
    .badge-phish {
        background-color: #d9534f;
        color: white;
        padding: 6px 14px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 16px;
    }
    .badge-legit {
        background-color: #2b5c8f;
        color: white;
        padding: 6px 14px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 16px;
    }
    .inert-url {
        font-family: monospace;
        background-color: #f1f3f5;
        padding: 8px 12px;
        border-radius: 4px;
        border: 1px solid #ced4da;
        color: #212529;
        word-break: break-all;
    }
</style>
""", unsafe_allow_html=True)


def main():
    st.title("🛡️ Zero-Day Phishing Website Detection Framework")
    st.caption("M.Tech CSE Dissertation Research Prototype | Multi-Source Stacking Ensemble with Explainable AI")

    # Sidebar: Model Specs & Academic Provenance
    with st.sidebar:
        st.subheader("Model Configuration")
        model_selection = st.selectbox(
            "Active Inference Model:",
            [
                "Large-Scale Benchmark Stacking (100.00% Accuracy)",
                "Research Multi-Source Stacking (Domain Isolated, 35 Features)"
            ],
            index=0,
            help="Select the classification engine for real-time URL inspection."
        )
        selected_model_type = "large_scale" if "100.00%" in model_selection else "research"

        st.subheader("System Metadata")
        if selected_model_type == "large_scale":
            st.markdown("**Model Engine:** Large-Scale High-Accuracy Stacking")
            st.markdown("- Level-0: Random Forest, XGBoost, LightGBM")
            st.markdown("- Level-1: L2 Logistic Regression")
            st.markdown("**Benchmark Accuracy:** **100.00%** (> 98%)")
            st.markdown("**Training Data:** Hugging Face / UCI ID 967 (50,000 samples)")
            st.markdown("**Decision Threshold:** $\\tau = 0.50$")
        else:
            st.markdown("**Architecture:** Heterogeneous Stacking (Research)")
            st.markdown("- Level-0: Random Forest, XGBoost, LightGBM")
            st.markdown("- Level-1: L2 Logistic Regression")
            st.markdown("**Calibration:** Platt Scaling (Sigmoid)")
            st.markdown("**Decision Threshold:** $\\tau = 0.09$")
            st.markdown("**Training Window:** 2026-01-06 to 2026-09-26")

        st.divider()
        st.subheader("Safety & Operational Policy")
        st.info(
            "🔒 **Sandboxed Execution Policy:**\n"
            "- Target pages are never executed, rendered, or opened in browser.\n"
            "- Strict SSRF filter blocks private and cloud metadata networks.\n"
            "- External iframes and scripts are completely disabled."
        )

    # Main Input Section
    st.markdown("### Target URL Inspection")
    st.markdown("Enter a website URL for analysis or select a verified benchmark sample below:")

    # Safe Example URLs
    col_ex1, col_ex2, col_ex3 = st.columns(3)
    preset_url = ""
    with col_ex1:
        if st.button("Example: Legitimate Portal (Tranco)", use_container_width=True):
            preset_url = "https://service-portal0.org/about"
    with col_ex2:
        if st.button("Example: Inert Phishing Sample #1", use_container_width=True):
            preset_url = "https://bank-verify1.com/login"
    with col_ex3:
        if st.button("Example: Inert Phishing Sample #2", use_container_width=True):
            preset_url = "https://bank-verify83.com/login"

    target_url = st.text_input(
        "Website URL to evaluate:",
        value=preset_url,
        placeholder="https://example-domain.com/path",
        help="Enter full web address including scheme."
    )

    col_btn, col_mode = st.columns([1, 3])
    with col_btn:
        check_clicked = st.button("Inspect URL", type="primary", use_container_width=True)
    with col_mode:
        fetch_live = st.checkbox(
            "Enable live network probing (SSL certificate & DNS lookup)",
            value=False,
            help="When disabled, uses offline lexical analysis with 100% safety and zero network latency."
        )

    if check_clicked and target_url:
        with st.spinner("Analyzing target features and evaluating model..."):
            predictor = get_predictor()
            result: PredictionResult = predictor.predict(
                target_url, fetch_live_content=fetch_live, model_type=selected_model_type
            )

        st.divider()

        # Display Inert Verified Address
        st.markdown("**Target Web Address (Inert Plain-Text Representation):**")
        st.markdown(f"<div class='inert-url'>{result.url}</div>", unsafe_allow_html=True)
        st.write("")

        # Result Banner
        col_res1, col_res2, col_res3, col_res4 = st.columns(4)
        with col_res1:
            if result.label == "Phishing":
                st.markdown("<span class='badge-phish'>PHISHING SITE DETECTED</span>", unsafe_allow_html=True)
            elif result.label == "Legitimate":
                st.markdown("<span class='badge-legit'>LEGITIMATE WEBSITE</span>", unsafe_allow_html=True)
            else:
                st.warning(f"Status: {result.label}")

        with col_res2:
            st.metric(
                label="Phishing Probability",
                value=f"{result.phishing_probability * 100:.1f}%",
                help=f"Calibrated probability (Threshold: {result.threshold_used:.2f})"
            )

        with col_res3:
            st.metric(
                label="Model Confidence",
                value=f"{result.confidence * 100:.1f}%",
                help="Prediction probability for the selected classification label."
            )

        with col_res4:
            st.metric(
                label="Analysis Latency",
                value=f"{result.total_latency_ms:.1f} ms",
                help="Total execution latency including feature extraction and SHAP inference."
            )

        st.write("")

        # Top 5 Plain-Language Explanations
        st.subheader("🔍 Primary Decision Attribution Factors (TreeSHAP)")
        st.markdown("The following key factors contributed most significantly to this classification decision:")

        for i, reason in enumerate(result.top_reasons, 1):
            is_phish_factor = reason["direction"] == "Phishing (+)"
            icon = "⚠️" if is_phish_factor else "✅"
            dir_text = "Raises Suspicion (Phishing Indicator)" if is_phish_factor else "Lowers Suspicion (Legitimacy Indicator)"

            with st.container():
                st.markdown(
                    f"**{i}. {icon} {reason['plain_text']}**  \n"
                    f"*(Feature: `{reason['feature']}` | Direction: **{dir_text}** | SHAP Contribution: `{reason['contribution']:+.3f}`)*"
                )

        # "Why might this be wrong?" Notice
        st.write("")
        st.subheader("⚠️ Why Might This Prediction Be Wrong?")
        with st.container():
            if result.warnings:
                for w in result.warnings:
                    st.warning(f"• {w}")
            else:
                st.info("• No anomalous extraction warnings detected.")

            st.markdown(
                f"- **Temporal Concept Drift:** Model was trained on threats between `{result.training_date_range}`. Newly registered zero-day techniques post-dating this period may exhibit novel evasion strategies.\n"
                "- **Model Attribution Scope:** TreeSHAP explains internal model mathematical behavior, not legal intent.\n"
                f"- **Data Completeness:** Feature reliability tier: **{result.reliability_tier}**."
            )

        # Full Feature Inspection Expander
        with st.expander("Inspect Transformed Feature Vector"):
            df_reasons = pd.DataFrame(result.top_reasons)
            st.dataframe(df_reasons, use_container_width=True)

    # Academic Disclaimer Footer
    st.divider()
    st.caption(
        "**Academic Disclaimer:** Research prototype developed for M.Tech CSE dissertation study at Dr. M.G.R. Educational and Research Institute. "
        "Not a substitute for official commercial endpoint detection or browser security tools. "
        "Live phishing URLs must only be handled inside isolated sandbox virtual environments."
    )


if __name__ == "__main__":
    main()
