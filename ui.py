"""
RetainAI - Customer Churn Prediction Platform (Streamlit Frontend)
Modern SaaS Dashboard featuring:
- Single Customer Real-Time Prediction
- Batch Customer CSV Upload, Validation, Prediction & Export
- Persistent Prediction History with Search, Filter, Export & Safe Clear
- API Monitoring & Observability Dashboard (Uptime, Latency, Status Codes & Event Logs)
- Deep green accents, responsive layout, and live health monitoring.
"""
from datetime import date, datetime
import io
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import requests
import streamlit as st

# Configure page metadata
st.set_page_config(
    page_title="RetainAI | Churn Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom SaaS CSS with high contrast, deep green accents, and toolbar clearance
st.markdown("""
<style>
    /* Header clearance: ensure content clears Streamlit's fixed top header/toolbar */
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
        margin-bottom: 0.8rem;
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
        margin-top: 4px;
    }
    .stButton>button:hover {
        background-color: #094025 !important;
        box-shadow: 0 2px 8px rgba(14, 95, 56, 0.25) !important;
    }

    /* High contrast text */
    label[data-testid="stWidgetLabel"] p,
    .stWidgetLabel p {
        color: #0f172a !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    .stButton>button,
    .stButton>button p,
    .stButton>button span {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] p {
        color: #0f172a !important;
    }

    /* Compact Sidebar */
    [data-testid="stSidebar"] {
        background-color: #f1f5f9;
        border-right: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem !important;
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

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        margin-bottom: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        border-radius: 6px 6px 0 0;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        color: #0e5f38 !important;
        border-bottom-color: #0e5f38 !important;
    }
</style>
""", unsafe_allow_html=True)

# Default API URL resolution and fallback
DEFAULT_FALLBACK_API_URL = "https://retainai-backend-ug3l.onrender.com"


def normalize_api_url(raw_url: Optional[str]) -> str:
    """Normalize and construct a complete, valid HTTPS/HTTP API backend URL.
    
    Ensures:
    - Safe fallback to DEFAULT_FALLBACK_API_URL if missing, empty, or whitespace.
    - Full HTTPS scheme including .onrender.com for Render-deployed backends.
    - Hostname slugs without domain (e.g. 'retainai-backend-ug3l') are expanded to full .onrender.com FQDN.
    - Generic service names ('retainai-backend') map cleanly to the active deployed fallback URL.
    - Localhost / 127.0.0.1 development endpoints are preserved with their ports.
    - Strips leading/trailing whitespace and trailing slashes.
    """
    if not raw_url:
        return DEFAULT_FALLBACK_API_URL

    url = str(raw_url).strip().rstrip("/")
    if not url:
        return DEFAULT_FALLBACK_API_URL

    # Preserve local development environments
    is_local = any(
        local_host in url
        for local_host in ("localhost", "127.0.0.1", "0.0.0.0")
    )
    if is_local:
        if not url.startswith(("http://", "https://")):
            return f"http://{url}"
        return url

    # Strip existing scheme to analyze the bare host
    stripped = url
    if stripped.startswith("https://"):
        stripped = stripped[8:]
    elif stripped.startswith("http://"):
        stripped = stripped[7:]

    # Remove any trailing path/slashes
    host_only = stripped.split("/")[0].strip()

    # Map generic blueprint service name to deployed backend URL
    if host_only in ("retainai-backend", "retainai-backend.onrender.com"):
        return DEFAULT_FALLBACK_API_URL

    # If it contains onrender.com, enforce https://
    if "onrender.com" in host_only:
        return f"https://{host_only}"

    # If it's a Render slug/hostname without dot (e.g. 'retainai-backend-ug3l')
    if "." not in host_only:
        return f"https://{host_only}.onrender.com"

    # Any other valid domain
    return f"https://{host_only}"


DEFAULT_API_URL = normalize_api_url(os.environ.get("API_URL"))

# Session state setup
if "tenure" not in st.session_state:
    st.session_state.tenure = 12
if "monthly_charges" not in st.session_state:
    st.session_state.monthly_charges = 70.0
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None


def check_api_health(api_base: str):
    url = f"{api_base}/health"
    try:
        t0 = time.time()
        resp = requests.get(url, timeout=2.5)
        latency_ms = int((time.time() - t0) * 1000)
        if resp.status_code == 200:
            return True, resp.json(), latency_ms
        return False, {"error": f"HTTP {resp.status_code}"}, latency_ms
    except requests.exceptions.RequestException:
        return False, {"error": "Service Unreachable"}, 0


def format_uptime(seconds: int) -> str:
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def validate_and_parse_csv(df: pd.DataFrame) -> Tuple[bool, List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if df is None or df.empty:
        return False, [], ["The uploaded CSV file contains no data rows."]

    if len(df) > 1000:
        return False, [], [f"File exceeds maximum batch limit of 1000 rows (found {len(df)} rows)."]

    cols_lower = [str(c).strip().lower() for c in df.columns]
    if len(cols_lower) != len(set(cols_lower)):
        return False, [], ["CSV header contains duplicate column names."]

    req_cols = {"tenure_months", "monthly_charges_usd"}
    missing = req_cols - set(cols_lower)
    if missing:
        return False, [], [f"Missing required column(s): {', '.join(sorted(missing))}. Expected 'tenure_months' and 'monthly_charges_usd'."]

    col_map = {str(c).strip().lower(): c for c in df.columns}
    tenure_col = col_map["tenure_months"]
    charges_col = col_map["monthly_charges_usd"]
    cid_col = col_map.get("customer_id", None)

    valid_records: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        row_num = idx + 1
        
        # Tenure validation
        raw_tenure = row[tenure_col]
        if pd.isna(raw_tenure) or raw_tenure == "":
            errors.append(f"Row {row_num}: 'tenure_months' is missing or null.")
            continue
        if isinstance(raw_tenure, bool):
            errors.append(f"Row {row_num}: 'tenure_months' cannot be a boolean ({raw_tenure}).")
            continue
        try:
            tenure_float = float(raw_tenure)
            if not math.isfinite(tenure_float):
                errors.append(f"Row {row_num}: 'tenure_months' must be a finite number.")
                continue
            if not tenure_float.is_integer():
                errors.append(f"Row {row_num}: 'tenure_months' must be an integer, got {tenure_float}.")
                continue
            tenure_int = int(tenure_float)
            if not (0 <= tenure_int <= 120):
                errors.append(f"Row {row_num}: 'tenure_months' ({tenure_int}) is out of supported range [0, 120].")
                continue
        except (ValueError, TypeError):
            errors.append(f"Row {row_num}: 'tenure_months' ({raw_tenure}) is not a valid number.")
            continue

        # Monthly Charges validation
        raw_charges = row[charges_col]
        if pd.isna(raw_charges) or raw_charges == "":
            errors.append(f"Row {row_num}: 'monthly_charges_usd' is missing or null.")
            continue
        if isinstance(raw_charges, bool):
            errors.append(f"Row {row_num}: 'monthly_charges_usd' cannot be a boolean ({raw_charges}).")
            continue
        try:
            charges_float = float(raw_charges)
            if not math.isfinite(charges_float):
                errors.append(f"Row {row_num}: 'monthly_charges_usd' must be a finite number (NaN/inf not allowed).")
                continue
            if not (0.0 <= charges_float <= 500.0):
                errors.append(f"Row {row_num}: 'monthly_charges_usd' (${charges_float:.2f}) is out of supported range [0.0, 500.0].")
                continue
        except (ValueError, TypeError):
            errors.append(f"Row {row_num}: 'monthly_charges_usd' ({raw_charges}) is not a valid numeric value.")
            continue

        cid = None
        if cid_col is not None and not pd.isna(row[cid_col]) and str(row[cid_col]).strip() != "":
            cid = str(row[cid_col]).strip()
        else:
            cid = f"ROW-{row_num}"

        valid_records.append({
            "customer_id": cid,
            "tenure_months": tenure_int,
            "monthly_charges_usd": round(charges_float, 2)
        })

    if errors:
        return False, [], errors

    return True, valid_records, []


# --- Left Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Service Settings")
    raw_input_url = st.text_input(
        "FastAPI Backend URL",
        value=DEFAULT_API_URL,
        help="Inference API target endpoint."
    )
    api_url = normalize_api_url(raw_input_url)

    is_healthy, health_info, latency = check_api_health(api_url)

    if is_healthy:
        st.markdown(f'<span class="badge badge-online">● Backend Online ({latency}ms)</span>', unsafe_allow_html=True)
        st.caption(f"Artifact: `{health_info.get('model_version', 'N/A')}`")
    else:
        st.markdown('<span class="badge badge-offline">● Backend Offline</span>', unsafe_allow_html=True)
        st.caption(f"Status: `{health_info.get('error', 'Down')}`")

    st.markdown("---")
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

    st.markdown("---")
    st.markdown("**Architecture Specs**")
    st.markdown("""
    - **Classifier**: Logistic Regression
    - **Single Route**: `POST /predict`
    - **Batch Route**: `POST /predict/batch`
    - **History Route**: `GET /history`
    - **Metrics Route**: `GET /metrics/summary`
    - **Engine**: FastAPI + Pydantic v2
    """)

    st.markdown("""
    <div class="disclaimer-card">
        <strong>Educational Baseline Notice</strong><br>
        This model utilizes standardized linear weights for educational demonstration and MLOps deployment practice. Not validated for real-world customer decisions.
    </div>
    """, unsafe_allow_html=True)


# --- Dashboard Main Header ---
st.markdown("""
<div class="dashboard-header">
    <div class="dashboard-title">📈 RetainAI: Customer Churn Prediction Platform</div>
    <div class="dashboard-subtitle">Real-time machine learning inference for customer retention risk evaluation and intervention planning.</div>
</div>
""", unsafe_allow_html=True)

# --- Organized Tabs: Single, Batch, History, and Monitoring ---
tab_single, tab_batch, tab_history, tab_monitoring = st.tabs([
    "👤 Single Customer Prediction",
    "📁 Batch Churn Prediction",
    "📜 Prediction History",
    "📊 API Monitoring"
])


# ==============================================================================
# TAB 1: SINGLE CUSTOMER PREDICTION
# ==============================================================================
with tab_single:
    col_form, col_result = st.columns([1, 1.15], gap="medium")

    with col_form:
        st.markdown("""
        <div class="card-title">👤 Customer Profile Input</div>
        <div class="card-subtitle">Specify account duration and billing tier to compute churn probability.</div>
        """, unsafe_allow_html=True)

        with st.form("churn_form"):
            cid_val = st.text_input(
                "Customer ID (Optional)",
                value="",
                placeholder="e.g. CUST-0012",
                help="Optional identifier to associate with this prediction."
            )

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
                    f"❌ Cannot reach backend at `{api_url}`. "
                    "Please verify the FastAPI server is running via: `python -m uvicorn api:app --port 8000`"
                )
            else:
                payload: Dict[str, Any] = {
                    "tenure_months": int(tenure_val),
                    "monthly_charges_usd": float(charges_val)
                }
                if cid_val.strip():
                    payload["customer_id"] = cid_val.strip()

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

                            st.progress(min(max(prob, 0.0), 1.0))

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
                        st.error(f"🔌 Failed to connect to FastAPI server at `{api_url}`.")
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


# ==============================================================================
# TAB 2: BATCH CUSTOMER CHURN PREDICTION
# ==============================================================================
with tab_batch:
    st.markdown("""
    <div class="card-title">📁 Batch Churn Prediction</div>
    <div class="card-subtitle">Upload a CSV file containing multiple customer profiles to evaluate retention risk in bulk.</div>
    """, unsafe_allow_html=True)

    col_upload, col_sample = st.columns([2.5, 1], gap="medium")
    
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Customer CSV File",
            type=["csv"],
            help="CSV must contain 'tenure_months' and 'monthly_charges_usd' columns. An optional 'customer_id' column is supported."
        )

    with col_sample:
        st.markdown("**Sample Template**")
        st.caption("Need a sample file to test batch predictions?")
        sample_csv_text = "customer_id,tenure_months,monthly_charges_usd\nCUST-101,3,120.00\nCUST-102,48,45.00\nCUST-103,12,80.00\nCUST-104,60,35.00\nCUST-105,6,100.00\n"
        st.download_button(
            label="📄 Download Sample CSV",
            data=sample_csv_text,
            file_name="sample_customers_batch.csv",
            mime="text/csv",
            use_container_width=True
        )

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            is_valid, parsed_records, validation_errors = validate_and_parse_csv(df_upload)

            if not is_valid:
                st.error("❌ **CSV Validation Failed**")
                st.markdown(f"Found **{len(validation_errors)}** issue(s) that must be resolved before executing inference:")
                for err in validation_errors[:15]:
                    st.markdown(f"- ⚠️ {err}")
                if len(validation_errors) > 15:
                    st.caption(f"... and {len(validation_errors) - 15} more error(s).")
            else:
                st.success(f"✅ **CSV Validated Successfully**: {len(parsed_records)} customer records ready for scoring.")
                
                with st.expander("🔍 Preview Validated Records", expanded=False):
                    preview_df = pd.DataFrame(parsed_records)
                    st.dataframe(preview_df.head(10), use_container_width=True)

                col_btn, _ = st.columns([1, 2])
                with col_btn:
                    run_batch = st.button("⚡ Generate Batch Predictions", use_container_width=True)

                if run_batch:
                    if not is_healthy:
                        st.error(f"❌ Cannot connect to FastAPI backend at `{api_url}`. Please ensure the backend server is running.")
                    else:
                        with st.spinner(f"Processing batch inference for {len(parsed_records)} customers via FastAPI..."):
                            try:
                                t0 = time.time()
                                batch_payload = {"batch": parsed_records}
                                resp = requests.post(
                                    f"{api_url}/predict/batch",
                                    json=batch_payload,
                                    headers={"Content-Type": "application/json"},
                                    timeout=15.0
                                )
                                batch_latency = int((time.time() - t0) * 1000)

                                if resp.status_code == 200:
                                    resp_data = resp.json()
                                    raw_preds = resp_data.get("predictions", [])
                                    
                                    rows = []
                                    high_risk_count = 0
                                    low_risk_count = 0
                                    total_prob = 0.0

                                    for p in raw_preds:
                                        prob = float(p.get("churn_probability", 0.0))
                                        prob_pct = round(prob * 100.0, 2)
                                        is_c = p.get("prediction", 0) == 1
                                        risk_label = "⚠️ High Risk" if is_c else "✅ Low Risk"
                                        
                                        if is_c:
                                            high_risk_count += 1
                                        else:
                                            low_risk_count += 1
                                        total_prob += prob_pct

                                        rows.append({
                                            "Customer ID": p.get("customer_id"),
                                            "Tenure (Months)": p.get("tenure_months"),
                                            "Monthly Charges ($)": f"${p.get('monthly_charges_usd'):.2f}",
                                            "Churn Probability (%)": f"{prob_pct:.1f}%",
                                            "Predicted Class": p.get("predicted_class"),
                                            "Risk Category": risk_label,
                                            "_raw_prob": prob,
                                            "_raw_prob_pct": prob_pct,
                                            "_prediction": p.get("prediction"),
                                            "_model_version": p.get("model_version")
                                        })

                                    st.session_state.batch_results = {
                                        "rows": rows,
                                        "total": len(rows),
                                        "high_risk": high_risk_count,
                                        "low_risk": low_risk_count,
                                        "avg_prob": round(total_prob / len(rows), 1) if rows else 0.0,
                                        "latency_ms": batch_latency
                                    }
                                    st.rerun()

                                elif resp.status_code == 422:
                                    err_detail = resp.json().get("detail", "Validation Failed")
                                    st.error(f"❌ Batch Validation Error (HTTP 422): {err_detail}")
                                else:
                                    st.error(f"❌ Backend Server Error (HTTP {resp.status_code}): {resp.text}")

                            except requests.exceptions.Timeout:
                                st.error("⏳ Batch request timed out (>15.0s). Try uploading a smaller batch.")
                            except requests.exceptions.ConnectionError:
                                st.error(f"🔌 Connection refused. Backend unreachable at `{api_url}`.")
                            except Exception as ex:
                                st.error(f"⚠️ Unexpected batch execution error: {str(ex)}")

        except Exception as file_ex:
            st.error(f"❌ Could not parse uploaded CSV file: {str(file_ex)}")

    if st.session_state.batch_results is not None:
        b_res = st.session_state.batch_results
        st.markdown("---")
        st.markdown("### 📊 Batch Prediction Results & Summary Metrics")
        
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Customers Processed</div>
                <div class="metric-chip-value">{b_res['total']}</div>
            </div>
            """, unsafe_allow_html=True)
        with s2:
            st.markdown(f"""
            <div class="metric-chip" style="border-left: 4px solid #ef4444;">
                <div class="metric-chip-label">High Risk (Churn)</div>
                <div class="metric-chip-value" style="color:#b91c1c;">{b_res['high_risk']} <span style="font-size:0.75rem; font-weight:normal;">({(b_res['high_risk']/b_res['total']*100):.1f}%)</span></div>
            </div>
            """, unsafe_allow_html=True)
        with s3:
            st.markdown(f"""
            <div class="metric-chip" style="border-left: 4px solid #10b981;">
                <div class="metric-chip-label">Low Risk (Retain)</div>
                <div class="metric-chip-value" style="color:#047857;">{b_res['low_risk']} <span style="font-size:0.75rem; font-weight:normal;">({(b_res['low_risk']/b_res['total']*100):.1f}%)</span></div>
            </div>
            """, unsafe_allow_html=True)
        with s4:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Average Churn Prob.</div>
                <div class="metric-chip-value">{b_res['avg_prob']}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)

        display_cols = [
            "Customer ID",
            "Tenure (Months)",
            "Monthly Charges ($)",
            "Churn Probability (%)",
            "Predicted Class",
            "Risk Category"
        ]
        results_df = pd.DataFrame(b_res["rows"])
        st.dataframe(results_df[display_cols], use_container_width=True, height=280)

        export_rows = []
        for r in b_res["rows"]:
            export_rows.append({
                "customer_id": r["Customer ID"],
                "tenure_months": r["Tenure (Months)"],
                "monthly_charges_usd": float(str(r["Monthly Charges ($)"]).replace("$", "")),
                "churn_probability": r["_raw_prob"],
                "churn_probability_pct": r["_raw_prob_pct"],
                "prediction": r["_prediction"],
                "predicted_class": r["Predicted Class"],
                "risk_category": str(r["Risk Category"]).replace("⚠️ ", "").replace("✅ ", ""),
                "model_version": r["_model_version"]
            })
        export_df = pd.DataFrame(export_rows)
        csv_buffer = io.StringIO()
        export_df.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()

        col_d1, col_d2 = st.columns([1, 2])
        with col_d1:
            st.download_button(
                label="📥 Download Predictions CSV",
                data=csv_data,
                file_name=f"churn_predictions_batch_{int(time.time())}.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_d2:
            st.caption("Export contains original features, probabilities, predicted classes, and model provenance in standard CSV format.")

    elif uploaded_file is None:
        st.markdown("""
        <div class="empty-state-box">
            <div style="font-size: 1.8rem; margin-bottom: 8px;">📊</div>
            <div style="font-size: 1.05rem; font-weight: 600; color: #1e293b; margin-bottom: 4px;">No Batch Data Loaded</div>
            <div style="font-size: 0.88rem; max-width: 440px; margin: 0 auto;">
                Upload a CSV file containing <code>tenure_months</code> and <code>monthly_charges_usd</code> to analyze multiple customer accounts simultaneously.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# TAB 3: PREDICTION HISTORY
# ==============================================================================
with tab_history:
    st.markdown("""
    <div class="card-title">📜 Persistent Prediction History</div>
    <div class="card-subtitle">Review, search, and export previously generated predictions stored securely in SQLite.</div>
    """, unsafe_allow_html=True)

    with st.expander("🔍 Filter & Search Prediction Records", expanded=True):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        
        with f_col1:
            filter_search = st.text_input("Search Customer ID", placeholder="e.g. CUST-101", value="")
        with f_col2:
            filter_type = st.selectbox("Prediction Type", ["All Types", "Single", "Batch"], index=0)
        with f_col3:
            filter_risk = st.selectbox("Risk Category", ["All Categories", "High Risk", "Low Risk"], index=0)
        with f_col4:
            filter_limit = st.selectbox("Records Limit", [50, 100, 250, 500, 1000], index=1)

    history_params: Dict[str, Any] = {"limit": filter_limit, "offset": 0}
    if filter_search.strip():
        history_params["customer_id"] = filter_search.strip()
    if filter_type != "All Types":
        history_params["prediction_type"] = filter_type.lower()
    if filter_risk == "High Risk":
        history_params["risk_category"] = "high"
    elif filter_risk == "Low Risk":
        history_params["risk_category"] = "low"

    history_data = None
    try:
        h_resp = requests.get(f"{api_url}/history", params=history_params, timeout=4.0)
        if h_resp.status_code == 200:
            history_data = h_resp.json()
        else:
            st.error(f"❌ Failed to fetch history from API (HTTP {h_resp.status_code}): {h_resp.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"🔌 Could not connect to API at `{api_url}` to retrieve history: {str(e)}")

    if history_data:
        total_stored = history_data.get("total_count", 0)
        high_risk_stored = history_data.get("high_risk_count", 0)
        low_risk_stored = history_data.get("low_risk_count", 0)
        avg_prob = history_data.get("avg_churn_probability", 0.0)
        avg_prob_pct = round(avg_prob * 100.0, 1)
        records = history_data.get("records", [])

        hs1, hs2, hs3, hs4 = st.columns(4)
        with hs1:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Total History Records</div>
                <div class="metric-chip-value">{total_stored}</div>
            </div>
            """, unsafe_allow_html=True)
        with hs2:
            st.markdown(f"""
            <div class="metric-chip" style="border-left: 4px solid #ef4444;">
                <div class="metric-chip-label">Historical High Risk</div>
                <div class="metric-chip-value" style="color:#b91c1c;">{high_risk_stored}</div>
            </div>
            """, unsafe_allow_html=True)
        with hs3:
            st.markdown(f"""
            <div class="metric-chip" style="border-left: 4px solid #10b981;">
                <div class="metric-chip-label">Historical Low Risk</div>
                <div class="metric-chip-value" style="color:#047857;">{low_risk_stored}</div>
            </div>
            """, unsafe_allow_html=True)
        with hs4:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Avg Historical Probability</div>
                <div class="metric-chip-value">{avg_prob_pct}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)

        if records:
            h_rows = []
            for r in records:
                prob = float(r.get("churn_probability", 0.0))
                prob_pct = round(prob * 100.0, 1)
                is_churn = r.get("prediction", 0) == 1
                risk_label = "⚠️ High Risk" if is_churn else "✅ Low Risk"
                
                raw_ts = str(r.get("timestamp_utc", ""))
                formatted_ts = raw_ts.replace("T", " ")[:19] if "T" in raw_ts else raw_ts

                h_rows.append({
                    "Record ID": r.get("id"),
                    "Timestamp (UTC)": formatted_ts,
                    "Type": str(r.get("prediction_type", "single")).upper(),
                    "Customer ID": r.get("customer_id"),
                    "Tenure": r.get("tenure_months"),
                    "Monthly Charges": f"${float(r.get('monthly_charges_usd', 0.0)):.2f}",
                    "Probability": f"{prob_pct}%",
                    "Predicted Class": r.get("predicted_class"),
                    "Risk Category": risk_label,
                    "_raw_prob": prob,
                    "_raw_prob_pct": prob_pct,
                    "_prediction": r.get("prediction"),
                    "_model_ver": r.get("model_version")
                })

            history_df = pd.DataFrame(h_rows)
            display_history_cols = [
                "Record ID",
                "Timestamp (UTC)",
                "Type",
                "Customer ID",
                "Tenure",
                "Monthly Charges",
                "Probability",
                "Predicted Class",
                "Risk Category"
            ]
            st.dataframe(history_df[display_history_cols], use_container_width=True, height=320)

            col_exp, col_clear = st.columns([2, 1.2], gap="large")
            
            with col_exp:
                export_h_rows = []
                for r in h_rows:
                    export_h_rows.append({
                        "id": r["Record ID"],
                        "timestamp_utc": r["Timestamp (UTC)"],
                        "prediction_type": r["Type"].lower(),
                        "customer_id": r["Customer ID"],
                        "tenure_months": r["Tenure"],
                        "monthly_charges_usd": float(str(r["Monthly Charges"]).replace("$", "")),
                        "churn_probability": r["_raw_prob"],
                        "churn_probability_pct": r["_raw_prob_pct"],
                        "prediction": r["_prediction"],
                        "predicted_class": r["Predicted Class"],
                        "risk_category": str(r["Risk Category"]).replace("⚠️ ", "").replace("✅ ", ""),
                        "model_version": r["_model_ver"]
                    })
                exp_h_df = pd.DataFrame(export_h_rows)
                h_buffer = io.StringIO()
                exp_h_df.to_csv(h_buffer, index=False)
                st.download_button(
                    label="📥 Export Filtered History (CSV)",
                    data=h_buffer.getvalue(),
                    file_name=f"prediction_history_export_{int(time.time())}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            with col_clear:
                with st.popover("🗑️ Clear History"):
                    st.markdown("⚠️ **Danger Zone**")
                    st.caption("Are you sure you want to permanently delete all prediction history records from the SQLite database?")
                    confirm_box = st.checkbox("Yes, permanently delete records", value=False)
                    if st.button("Confirm & Delete", type="primary", use_container_width=True):
                        if confirm_box:
                            try:
                                del_resp = requests.delete(f"{api_url}/history?confirmed=true", timeout=4.0)
                                if del_resp.status_code == 200:
                                    st.success("History database successfully cleared.")
                                    time.sleep(0.5)
                                    st.rerun()
                                else:
                                    st.error(f"Error clearing history: {del_resp.text}")
                            except Exception as d_err:
                                st.error(f"Connection error: {d_err}")
                        else:
                            st.warning("Please check the confirmation box before deleting.")

        else:
            st.markdown("""
            <div class="empty-state-box">
                <div style="font-size: 1.8rem; margin-bottom: 8px;">📭</div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #1e293b; margin-bottom: 4px;">No History Records Found</div>
                <div style="font-size: 0.88rem; max-width: 440px; margin: 0 auto;">
                    No prediction records match the active filters. Run single or batch predictions to populate persistent history.
                </div>
            </div>
            """, unsafe_allow_html=True)


# ==============================================================================
# TAB 4: API MONITORING & OBSERVABILITY DASHBOARD
# ==============================================================================
with tab_monitoring:
    col_m_head, col_m_refresh = st.columns([3, 1])
    with col_m_head:
        st.markdown("""
        <div class="card-title">📊 Real-Time API Monitoring & Observability</div>
        <div class="card-subtitle">Live request telemetry, endpoint volumes, latency percentiles, and active process health.</div>
        """, unsafe_allow_html=True)
    with col_m_refresh:
        if st.button("🔄 Refresh Telemetry", use_container_width=True):
            st.rerun()

    # Fetch live telemetry from FastAPI backend
    metrics_summary = None
    metrics_recent = None
    try:
        m_resp = requests.get(f"{api_url}/metrics/summary", timeout=3.0)
        if m_resp.status_code == 200:
            metrics_summary = m_resp.json()
        rec_resp = requests.get(f"{api_url}/metrics/recent", timeout=3.0)
        if rec_resp.status_code == 200:
            metrics_recent = rec_resp.json()
    except requests.exceptions.RequestException as e:
        st.error(f"🔌 Could not connect to FastAPI monitoring endpoint at `{api_url}/metrics/summary`: {str(e)}")

    if metrics_summary:
        uptime_fmt = format_uptime(metrics_summary.get("uptime_seconds", 0))
        m_ready = metrics_summary.get("model_ready", False)
        m_ver = metrics_summary.get("model_version", "unknown")
        tot_req = metrics_summary.get("total_requests", 0)
        succ_req = metrics_summary.get("successful_requests", 0)
        fail_req = metrics_summary.get("failed_requests", 0)
        succ_rate = metrics_summary.get("success_rate_pct", 100.0)
        pred_traffic = metrics_summary.get("prediction_traffic_requests", 0)
        avg_lat = metrics_summary.get("avg_latency_ms", 0.0)
        p95_lat = metrics_summary.get("p95_latency_ms", 0.0)

        # Row 1: System Status & Performance
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Server State & Model</div>
                <div class="metric-chip-value" style="color:#047857;">● { 'Ready (' + m_ver + ')' if m_ready else 'Unhealthy' }</div>
            </div>
            """, unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Process Uptime</div>
                <div class="metric-chip-value">{uptime_fmt}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc3:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Average Latency</div>
                <div class="metric-chip-value">{avg_lat} ms</div>
            </div>
            """, unsafe_allow_html=True)
        with mc4:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">P95 Latency</div>
                <div class="metric-chip-value">{p95_lat} ms</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)

        # Row 2: Traffic Volumes & Health
        tc1, tc2, tc3, tc4 = st.columns(4)
        with tc1:
            st.markdown(f"""
            <div class="metric-chip">
                <div class="metric-chip-label">Total HTTP Requests</div>
                <div class="metric-chip-value">{tot_req}</div>
            </div>
            """, unsafe_allow_html=True)
        with tc2:
            st.markdown(f"""
            <div class="metric-chip" style="border-left: 4px solid #10b981;">
                <div class="metric-chip-label">Prediction Traffic</div>
                <div class="metric-chip-value">{pred_traffic} requests</div>
            </div>
            """, unsafe_allow_html=True)
        with tc3:
            st.markdown(f"""
            <div class="metric-chip" style="border-left: 4px solid #10b981;">
                <div class="metric-chip-label">Success Rate</div>
                <div class="metric-chip-value" style="color:#047857;">{succ_rate}% <span style="font-size:0.75rem; font-weight:normal;">({succ_req})</span></div>
            </div>
            """, unsafe_allow_html=True)
        with tc4:
            fail_color = "#b91c1c" if fail_req > 0 else "#047857"
            st.markdown(f"""
            <div class="metric-chip" style="border-left: 4px solid { '#ef4444' if fail_req > 0 else '#10b981' };">
                <div class="metric-chip-label">Failed Requests (4xx/5xx)</div>
                <div class="metric-chip-value" style="color:{fail_color};">{fail_req}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 18px;'></div>", unsafe_allow_html=True)

        # Charts Section
        if tot_req > 0:
            ch_col1, ch_col2 = st.columns(2, gap="medium")
            
            with ch_col1:
                st.markdown("**Traffic Volume by Endpoint**")
                endpoint_counts = metrics_summary.get("endpoint_counts", {})
                if endpoint_counts:
                    df_endpoints = pd.DataFrame(
                        list(endpoint_counts.items()),
                        columns=["Endpoint", "Request Count"]
                    ).set_index("Endpoint")
                    st.bar_chart(df_endpoints, use_container_width=True, height=220)
                else:
                    st.caption("No endpoint traffic data available.")

            with ch_col2:
                st.markdown("**HTTP Status Distribution**")
                status_codes = metrics_summary.get("status_codes", {})
                if status_codes:
                    df_status = pd.DataFrame(
                        list(status_codes.items()),
                        columns=["Status Code", "Count"]
                    ).set_index("Status Code")
                    st.bar_chart(df_status, use_container_width=True, height=220)
                else:
                    st.caption("No status code data available.")

            # Recent Latency Line Chart
            if metrics_recent and metrics_recent.get("recent_requests"):
                st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
                st.markdown("**Recent Request Latency Trend (ms)**")
                req_events = metrics_recent.get("recent_requests", [])
                if req_events:
                    lat_series = [r["latency_ms"] for r in reversed(req_events)]
                    st.line_chart(lat_series, use_container_width=True, height=180)

            # Recent Request Events Table
            if metrics_recent and metrics_recent.get("recent_requests"):
                st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)
                st.markdown("**Recent Monitored Request Stream**")
                display_recent = []
                for re in metrics_recent.get("recent_requests", [])[:20]:
                    ts_clean = str(re.get("timestamp", "")).replace("T", " ")[:19]
                    display_recent.append({
                        "Timestamp (UTC)": ts_clean,
                        "Method": re.get("method"),
                        "Endpoint": re.get("endpoint"),
                        "Status": re.get("status_code"),
                        "Latency": f"{re.get('latency_ms')} ms"
                    })
                st.dataframe(pd.DataFrame(display_recent), use_container_width=True, height=220)

            # Error Event Log (if errors exist)
            if metrics_recent and metrics_recent.get("recent_errors"):
                st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
                st.markdown("⚠️ **Recent Error Events (Non-PII)**")
                display_errors = []
                for ee in metrics_recent.get("recent_errors", [])[:10]:
                    ts_clean = str(ee.get("timestamp", "")).replace("T", " ")[:19]
                    display_errors.append({
                        "Timestamp (UTC)": ts_clean,
                        "Method": ee.get("method"),
                        "Endpoint": ee.get("endpoint"),
                        "Status": ee.get("status_code"),
                        "Message": ee.get("message")
                    })
                st.dataframe(pd.DataFrame(display_errors), use_container_width=True)

        else:
            st.markdown("""
            <div class="empty-state-box">
                <div style="font-size: 1.8rem; margin-bottom: 8px;">📊</div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #1e293b; margin-bottom: 4px;">No Telemetry Recorded Yet</div>
                <div style="font-size: 0.88rem; max-width: 440px; margin: 0 auto;">
                    The server has just started. Send single or batch predictions to start generating request volume, latency, and status observations.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.caption("ℹ️ Telemetry metrics reflect the active in-memory Uvicorn process since its last restart. Persistent customer inference history is stored separately in SQLite.")
