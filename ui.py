"""
Streamlit Frontend for Customer Churn Analytics & Prediction.
Design:
- Modern SaaS aesthetic with deep green accents (#0e5f38, #134e4a).
- Clean white/soft-neutral layout with structured metric cards.
- Real-time API health monitoring and diagnostic pills.
- Graceful HTTP error handling without raw traceback dumps.
"""
import os
import time
import requests
import streamlit as st

# Configure page metadata
st.set_page_config(
    page_title="RetainAI | Churn Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom SaaS CSS Styling with Deep Green Accents
st.markdown("""
<style>
    /* Global styles */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Headings */
    h1, h2, h3 {
        color: #064e3b !important;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    /* Cards and containers */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        margin-bottom: 20px;
    }
    
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .badge-online {
        background-color: #d1fae5;
        color: #065f46;
        border: 1px solid #a7f3d0;
    }
    
    .badge-offline {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }
    
    .badge-neutral {
        background-color: #f1f5f9;
        color: #334155;
        border: 1px solid #e2e8f0;
    }
    
    /* Result Highlights */
    .result-risk-high {
        background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%);
        border: 1px solid #fecdd3;
        border-radius: 12px;
        padding: 24px;
        color: #9f1239;
    }
    
    .result-risk-low {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 1px solid #bbf7d0;
        border-radius: 12px;
        padding: 24px;
        color: #14532d;
    }

    /* Buttons */
    .stButton>button {
        background-color: #0e5f38 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 10px 24px !important;
        transition: all 0.2s ease-in-out;
    }
    
    .stButton>button:hover {
        background-color: #094025 !important;
        box-shadow: 0 4px 12px rgba(14, 95, 56, 0.25);
    }
    
    /* Disclaimer */
    .disclaimer-box {
        background-color: #fffbeb;
        border-left: 4px solid #f59e0b;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        font-size: 0.88rem;
        color: #92400e;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)


# Default API URL resolution
DEFAULT_API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# Initialize session state presets
if "tenure" not in st.session_state:
    st.session_state.tenure = 12
if "monthly_charges" not in st.session_state:
    st.session_state.monthly_charges = 70.0


def check_api_health(api_base: str):
    url = f"{api_base}/health"
    try:
        t0 = time.time()
        resp = requests.get(url, timeout=3.0)
        latency_ms = int((time.time() - t0) * 1000)
        if resp.status_code == 200:
            return True, resp.json(), latency_ms
        return False, {"error": f"HTTP {resp.status_code}"}, latency_ms
    except requests.exceptions.RequestException as e:
        return False, {"error": str(e)}, 0


# --- Sidebar Navigation & Settings ---
with st.sidebar:
    st.markdown("### ⚙️ Service Settings")
    api_url = st.text_input(
        "FastAPI Backend URL",
        value=DEFAULT_API_URL,
        help="Target URL for inference requests. Defaults to local or API_URL environment variable."
    ).rstrip("/")

    is_healthy, health_info, latency = check_api_health(api_url)

    if is_healthy:
        st.markdown(f'<span class="status-badge badge-online">● Backend Online ({latency}ms)</span>', unsafe_allow_html=True)
        st.caption(f"Artifact Version: `{health_info.get('model_version', 'N/A')}`")
    else:
        st.markdown('<span class="status-badge badge-offline">● Backend Offline</span>', unsafe_allow_html=True)
        st.caption(f"Error: `{health_info.get('error', 'Unreachable')}`")

    st.markdown("---")
    st.markdown("### 🧪 Quick Presets")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("New Customer", use_container_width=True):
            st.session_state.tenure = 2
            st.session_state.monthly_charges = 110.0
            st.rerun()
    with col_p2:
        if st.button("Loyal Customer", use_container_width=True):
            st.session_state.tenure = 48
            st.session_state.monthly_charges = 45.0
            st.rerun()

    st.markdown("---")
    st.markdown("### ℹ️ Model Architecture")
    st.markdown("""
    - **Classifier**: Standardized Logistic Regression
    - **Inference Route**: `POST /predict`
    - **Health Probe**: `GET /health`
    - **API Framework**: FastAPI + Pydantic v2
    """)

    st.markdown("""
    <div class="disclaimer-box">
        <strong>Educational Baseline Notice:</strong><br>
        The default model uses standardized linear weights for demonstration purposes. It has not been validated on proprietary production customer cohorts.
    </div>
    """, unsafe_allow_html=True)


# --- Main Dashboard Header ---
st.markdown("## 📈 RetainAI: Customer Churn Prediction Platform")
st.markdown(
    "Analyze customer retention risk in real time using automated machine learning inference. "
    "Inputs are validated against strict business constraints before execution."
)
st.markdown("---")

# --- Layout: 2 Columns ---
col_input, col_result = st.columns([1.1, 1.3], gap="large")

with col_input:
    st.markdown("### 👤 Customer Profile Input")
    st.caption("Adjust subscription attributes to calculate likelihood of churn.")

    with st.form("churn_prediction_form"):
        tenure_input = st.number_input(
            "Account Tenure (Months)",
            min_value=0,
            max_value=120,
            value=int(st.session_state.tenure),
            step=1,
            help="Total duration the customer has been subscribed (0 to 120 months)."
        )

        charges_input = st.number_input(
            "Monthly Charges ($ USD)",
            min_value=0.0,
            max_value=500.0,
            value=float(st.session_state.monthly_charges),
            step=5.0,
            format="%.2f",
            help="Current recurring monthly billing amount (0.0 to 500.0 USD)."
        )

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("⚡ Predict Churn Risk", use_container_width=True)

with col_result:
    st.markdown("### 📊 Prediction & Risk Analytics")

    if submitted:
        if not is_healthy:
            st.error(
                f"❌ Cannot connect to FastAPI backend at `{api_url}`. "
                "Ensure the server is running (`python -m uvicorn api:app --port 8000`)."
            )
        else:
            payload = {
                "tenure_months": int(tenure_input),
                "monthly_charges_usd": float(charges_input)
            }
            
            with st.spinner("Executing real-time inference via REST API..."):
                try:
                    t_start = time.time()
                    resp = requests.post(
                        f"{api_url}/predict",
                        json=payload,
                        headers={"Content-Type": "application/json"},
                        timeout=5.0
                    )
                    elapsed_ms = int((time.time() - t_start) * 1000)

                    if resp.status_code == 200:
                        data = resp.json()
                        prob = data.get("churn_probability", 0.0)
                        prob_pct = prob * 100.0
                        is_churn = data.get("prediction", 0) == 1
                        predicted_label = data.get("predicted_class", "Likely to Churn" if is_churn else "Unlikely to Churn")
                        model_ver = data.get("model_version", "unknown")

                        # Display High / Low risk customized card
                        if is_churn:
                            st.markdown(f"""
                            <div class="result-risk-high">
                                <h3 style="margin-top:0; color:#9f1239 !important;">⚠️ High Risk: {predicted_label}</h3>
                                <p style="font-size: 1.1rem; margin-bottom: 8px;">Estimated Churn Probability: <strong>{prob_pct:.1f}%</strong></p>
                                <p style="font-size: 0.9rem; opacity: 0.9;">The subscriber profile exhibits elevated risk indicators due to a combination of short tenure and high pricing tier.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="result-risk-low">
                                <h3 style="margin-top:0; color:#14532d !important;">✅ Low Risk: {predicted_label}</h3>
                                <p style="font-size: 1.1rem; margin-bottom: 8px;">Estimated Churn Probability: <strong>{prob_pct:.1f}%</strong></p>
                                <p style="font-size: 0.9rem; opacity: 0.9;">The subscriber exhibits stable retention metrics with low probability of cancellation.</p>
                            </div>
                            """, unsafe_allow_html=True)

                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        # Progress bar visualizer
                        st.write("**Probability Gauge**")
                        st.progress(min(max(prob, 0.0), 1.0))

                        # Detailed metrics breakdown
                        m_col1, m_col2, m_col3 = st.columns(3)
                        with m_col1:
                            st.metric("Churn Probability", f"{prob_pct:.1f}%")
                        with m_col2:
                            st.metric("Model Version", model_ver)
                        with m_col3:
                            st.metric("API Latency", f"{elapsed_ms} ms")

                        # Recommended retention actions
                        st.markdown("#### 💡 Recommended Next Action")
                        if is_churn:
                            st.warning(
                                "🎯 **Retention Strategy**: Schedule account manager outreach, offer a 15% annual loyalty contract discount, and trigger a customer satisfaction pulse survey."
                            )
                        else:
                            st.success(
                                "🌟 **Loyalty Strategy**: Account is healthy. Consider cross-selling premium add-ons or inviting customer to our VIP beta advisory board."
                            )

                    elif resp.status_code == 422:
                        detail = resp.json().get("detail", "Validation Error")
                        st.error(f"❌ Input Validation Error (HTTP 422): {detail}")
                    else:
                        st.error(f"❌ Server Error (HTTP {resp.status_code}): {resp.text}")

                except requests.exceptions.Timeout:
                    st.error("⏳ API Request Timed Out. The server took longer than 5 seconds to respond.")
                except requests.exceptions.ConnectionError:
                    st.error("🔌 Connection Refused. Failed to reach the backend service.")
                except Exception as ex:
                    st.error(f"⚠️ Unexpected client error: {str(ex)}")

    else:
        # Default empty state
        st.info("👈 Enter customer tenure and monthly charges, then click **Predict Churn Risk** to query the model.")
        
        st.markdown("""
        <div class="metric-card">
            <h4>📋 System Overview</h4>
            <ul>
                <li><strong>Strict Type & Range Validation</strong>: Prevents NaN, infinite floats, booleans, and negative numbers.</li>
                <li><strong>RESTful Architecture</strong>: Frontend decoupled from ML inference core.</li>
                <li><strong>Container Ready</strong>: Standardized Docker configuration for cloud deployment.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
