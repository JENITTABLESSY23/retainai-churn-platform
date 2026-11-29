"""
RetainAI - Customer Churn Prediction Platform (Streamlit Frontend)
Modern SaaS Dashboard with deep green accents, compact layout,
and real-time HTTP integration with FastAPI inference backend.
"""
import os
import time
import requests
import streamlit as st

# Configure page metadata
st.set_page_config(
    page_title="RetainAI | Churn Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom SaaS CSS with tight spacing, deep green accents, and no wasted whitespace
st.markdown("""
<style>
    /* Remove default excessive Streamlit top margin */
    header[data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.85) !important;
        backdrop-filter: blur(8px) !important;
    }
    .block-container {
        padding-top: 3.8rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1250px !important;
    }
    
    /* Body & Fonts */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Main Header styling */
    .dashboard-header {
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #e2e8f0;
    }
    .dashboard-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #064e3b;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .dashboard-subtitle {
        font-size: 0.92rem;
        color: #64748b;
        margin-top: 2px;
        margin-bottom: 0;
    }

    /* Standard Card Container */
    .ui-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        margin-bottom: 14px;
    }
    
    .card-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .card-subtitle {
        font-size: 0.84rem;
        color: #64748b;
        margin-bottom: 14px;
    }

    /* Badges */
    .badge {
        display: inline-flex;
        align-items: center;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-online {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }
    .badge-offline {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }
    
    /* Prediction Output Cards */
    .risk-banner-high {
        background: #fff1f2;
        border: 1px solid #fecdd3;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }
    .risk-banner-low {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }
    
    .risk-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 6px;
    }
    .risk-title-high {
        font-size: 1.15rem;
        font-weight: 700;
        color: #9f1239;
        margin: 0;
    }
    .risk-title-low {
        font-size: 1.15rem;
        font-weight: 700;
        color: #166534;
        margin: 0;
    }
    
    .prob-large {
        font-size: 2.1rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 2px 0;
    }
    .prob-large-high { color: #be123c; }
    .prob-large-low { color: #15803d; }
    
    .metric-chip {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 8px 12px;
        text-align: center;
    }
    .metric-chip-label {
        font-size: 0.72rem;
        color: #64748b;
        text-transform: uppercase;
        font-weight: 600;
    }
    .metric-chip-value {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 2px;
    }

    /* Primary Predict Button */
    .stButton>button {
        background-color: #0e5f38 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        border-radius: 6px !important;
        border: none !important;
        padding: 9px 18px !important;
        width: 100% !important;
        transition: all 0.15s ease-in-out;
        margin-top: 6px;
    }
    .stButton>button:hover {
        background-color: #094025 !important;
        box-shadow: 0 2px 8px rgba(14, 95, 56, 0.25) !important;
    }

    /* Compact Sidebar */
    [data-testid="stSidebar"] {
        background-color: #f1f5f9;
        border-right: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 3.8rem !important;
        padding-left: 1.2rem !important;
        padding-right: 1.2rem !important;
    }

    /* Disclaimer Callout */
    .disclaimer-card {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #f59e0b;
        padding: 10px 12px;
        border-radius: 6px;
        font-size: 0.8rem;
        color: #92400e;
        line-height: 1.4;
        margin-top: 10px;
    }
    
    /* Sleek empty state box */
    .empty-state-box {
        background: #ffffff;
        border: 1px dashed #cbd5e1;
        border-radius: 8px;
        padding: 36px 20px;
        text-align: center;
        color: #64748b;
    }

    /* Ensure high contrast for all widget labels */
    label[data-testid="stWidgetLabel"] p,
    .stWidgetLabel p {
        color: #0f172a !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    
    /* Ensure button text remains crisp white */
    .stButton>button,
    .stButton>button p,
    .stButton>button span {
        color: #ffffff !important;
        background-color: #0e5f38 !important;
    }
    
    /* Ensure sidebar headings and text have strong contrast */
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] p {
        color: #0f172a !important;
    }

</style>
""", unsafe_allow_html=True)

# Default API URL resolution
DEFAULT_API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# Session state setup
if "tenure" not in st.session_state:
    st.session_state.tenure = 12
if "monthly_charges" not in st.session_state:
    st.session_state.monthly_charges = 70.0


def check_api_health(api_base: str):
    url = f"{api_base}/health"
    try:
        t0 = time.time()
        resp = requests.get(url, timeout=2.5)
        latency_ms = int((time.time() - t0) * 1000)
        if resp.status_code == 200:
            return True, resp.json(), latency_ms
        return False, {"error": f"HTTP {resp.status_code}"}, latency_ms
    except requests.exceptions.RequestException as e:
        return False, {"error": "Service Unreachable"}, 0


# --- Left Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Service Settings")
    api_url = st.text_input(
        "FastAPI Backend URL",
        value=DEFAULT_API_URL,
        help="Inference API target endpoint."
    ).rstrip("/")

    is_healthy, health_info, latency = check_api_health(api_url)

    if is_healthy:
        st.markdown(f'<span class="badge badge-online">● Backend Online ({latency}ms)</span>', unsafe_allow_html=True)
        st.caption(f"Artifact: {health_info.get('model_version', 'N/A')}")
    else:
        st.markdown('<span class="badge badge-offline">● Backend Offline</span>', unsafe_allow_html=True)
        st.caption(f"Status: {health_info.get('error', 'Down')}")

    st.markdown("--- ")
    st.markdown("**Quick Profile Presets**")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("⚡ New User", use_container_width=True, help="Short tenure, high charges"):
            st.session_state.tenure = 3
            st.session_state.monthly_charges = 115.0
            st.rerun()
    with col_p2:
        if st.button("🛡️ Loyal User", use_container_width=True, help="Long tenure, low charges"):
            st.session_state.tenure = 48
            st.session_state.monthly_charges = 45.0
            st.rerun()

    st.markdown("--- ")
    st.markdown("**Architecture Specs**")
    st.markdown("""
    - **Model**: Logistic Regression
    - **Inference**: POST /predict
    - **Health Probe**: GET /health
    - **Engine**: FastAPI + Pydantic v2
    """)

    st.markdown("""
    <div class="disclaimer-card">
        <strong>Educational Baseline Notice</strong><br>
        This model utilizes standardized linear weights for educational demonstration and MLOps deployment practice. Not validated for production customer decisions.
    </div>
    """, unsafe_allow_html=True)


# --- Dashboard Main Header ---
st.markdown("""
<div class="dashboard-header">
    <div class="dashboard-title">📈 RetainAI: Customer Churn Prediction Platform</div>
    <div class="dashboard-subtitle">Real-time machine learning inference for customer retention risk evaluation and intervention planning.</div>
</div>
""", unsafe_allow_html=True)

# --- Balanced 2-Column Layout ---
col_form, col_result = st.columns([1, 1.15], gap="medium")

with col_form:
    st.markdown("""
    <div class="card-title">👤 Customer Profile Input</div>
    <div class="card-subtitle">Specify account duration and billing tier to compute churn probability.</div>
    """, unsafe_allow_html=True)

    with st.form("churn_form"):
        tenure_val = st.number_input(
            "Account Tenure (Months)",
            min_value=0,
            max_value=120,
            value=int(st.session_state.tenure),
            step=1,
            help="Duration of subscription (0 to 120 months)"
        )

        charges_val = st.number_input(
            "Monthly Charges ($ USD)",
            min_value=0.0,
            max_value=500.0,
            value=float(st.session_state.monthly_charges),
            step=5.0,
            format="%.2f",
            help="Recurring monthly billing amount (0 to 500 USD)"
        )

        predict_btn = st.form_submit_button("⚡ Predict Churn Risk", use_container_width=True)


with col_result:
    st.markdown("""
    <div class="card-title">📊 Prediction & Risk Analytics</div>
    <div class="card-subtitle">Model output, probability breakdown, and actionable retention strategies.</div>
    """, unsafe_allow_html=True)

    if predict_btn:
        if not is_healthy:
            st.error(
                f"❌ Cannot reach backend at {api_url}. "
                "Please verify the FastAPI server is running via: python -m uvicorn api:app --port 8000"
            )
        else:
            payload = {
                "tenure_months": int(tenure_val),
                "monthly_charges_usd": float(charges_val)
            }
            with st.spinner("Executing real-time inference via REST API..."):
                try:
                    t_start = time.time()
                    resp = requests.post(
                        f"{api_url}/predict",
                        json=payload,
                        headers={"Content-Type": "application/json"},
                        timeout=4.0
                    )
                    latency_ms = int((time.time() - t_start) * 1000)

                    if resp.status_code == 200:
                        data = resp.json()
                        prob = float(data.get("churn_probability", 0.0))
                        prob_pct = prob * 100.0
                        is_churn = data.get("prediction", 0) == 1
                        predicted_label = data.get("predicted_class", "Likely to Churn" if is_churn else "Unlikely to Churn")
                        model_ver = data.get("model_version", "unknown")

                        # Dynamic result card
                        if is_churn:
                            st.markdown(f"""
                            <div class="risk-banner-high">
                                <div class="risk-header">
                                    <div class="risk-title-high">⚠️ High Risk: {predicted_label}</div>
                                    <span class="badge" style="background:#ffe4e6; color:#9f1239; border:1px solid #fecdd3;">ELEVATED RISK</span>
                                </div>
                                <div class="prob-large prob-large-high">{prob_pct:.1f}%</div>
                                <div style="font-size:0.86rem; color:#881337;">High probability of cancellation detected due to short tenure relative to pricing tier.</div>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="risk-banner-low">
                                <div class="risk-header">
                                    <div class="risk-title-low">✅ Low Risk: {predicted_label}</div>
                                    <span class="badge" style="background:#dcfce7; color:#166534; border:1px solid #bbf7d0;">STABLE ACCOUNT</span>
                                </div>
                                <div class="prob-large prob-large-low">{prob_pct:.1f}%</div>
                                <div style="font-size:0.86rem; color:#14532d;">Low probability of churn. Subscriber metrics indicate strong account retention.</div>
                            </div>
                            """, unsafe_allow_html=True)

                        # Probability Meter
                        st.progress(min(max(prob, 0.0), 1.0))

                        # Compact Metrics Summary
                        m1, m2, m3 = st.columns(3)
                        with m1:
                            st.markdown(f"""
                            <div class="metric-chip">
                                <div class="metric-chip-label">Probability</div>
                                <div class="metric-chip-value">{prob_pct:.1f}%</div>
                            </div>
                            """, unsafe_allow_html=True)
                        with m2:
                            st.markdown(f"""
                            <div class="metric-chip">
                                <div class="metric-chip-label">Classification</div>
                                <div class="metric-chip-value">{predicted_label}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        with m3:
                            st.markdown(f"""
                            <div class="metric-chip">
                                <div class="metric-chip-label">API Latency</div>
                                <div class="metric-chip-value">{latency_ms} ms</div>
                            </div>
                            """, unsafe_allow_html=True)

                        # Actionable Next Steps
                        st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
                        if is_churn:
                            st.warning(
                                "💡 **Recommended Action**: Trigger proactive outreach call, offer a 15% annual commitment discount, and conduct an onboarding health review."
                            )
                        else:
                            st.success(
                                "🌟 **Recommended Action**: Account is healthy. Eligible for premium add-ons cross-sell and VIP feature beta enrollment."
                            )

                    elif resp.status_code == 422:
                        detail = resp.json().get("detail", "Validation Failed")
                        st.error(f"❌ Validation Error (HTTP 422): {detail}")
                    else:
                        st.error(f"❌ Server Error (HTTP {resp.status_code}): {resp.text}")

                except requests.exceptions.Timeout:
                    st.error("⏳ Inference request timed out (>4.0s).")
                except requests.exceptions.ConnectionError:
                    st.error(f"🔌 Failed to connect to FastAPI server at {api_url}.")
                except Exception as ex:
                    st.error(f"⚠️ Client error: {str(ex)}")

    else:
        st.markdown("""
        <div class="empty-state-box">
            <div style="font-size: 1.8rem; margin-bottom: 8px;">🎯</div>
            <div style="font-size: 1.05rem; font-weight: 600; color: #1e293b; margin-bottom: 4px;">Ready for Inference</div>
            <div style="font-size: 0.88rem; max-width: 360px; margin: 0 auto;">
                Adjust customer subscription metrics on the left and click <strong>Predict Churn Risk</strong> to run real-time inference.
            </div>
        </div>
        """, unsafe_allow_html=True)
