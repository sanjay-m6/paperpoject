@echo off
title Zero-Day Phishing Detection Framework
echo =======================================================
echo Starting Phishing Detection Web Application...
echo Local URL: http://localhost:8501
echo =======================================================
streamlit run app/app.py --server.port 8501
pause
