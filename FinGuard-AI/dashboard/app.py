
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from pathlib import Path

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FinGuard AI",
    page_icon="🛡️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

ROOT = Path(__file__).resolve().parent.parent / "FinGuard-AI"
DATA_PATH = ROOT / "data" / "processed" / "banksim_day2_features.csv"


# --------------------------------------------------
# 2. API FUNCTIONS
# --------------------------------------------------

def api_get(endpoint):
    try:
        response = requests.get(
            f"{API_URL}{endpoint}",
            timeout=30
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        st.error(f"API connection error: {error}")
        return None


def api_post(endpoint, payload):
    try:
        response = requests.post(
            f"{API_URL}{endpoint}",
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        st.error(f"API request failed: {error}")
        if getattr(error, "response", None) is not None:
            st.code(error.response.text)
        return None


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


df = load_data()


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.title("🛡️ FinGuard AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Transaction Analysis",
        "Fraud Investigation",
        "Investigation Cases"
    ]
)

st.sidebar.divider()

st.sidebar.caption("AI-powered financial fraud monitoring")

health = api_get("/health")

if health:
    st.sidebar.success("API connected")
else:
    st.sidebar.error("API unavailable")


# --------------------------------------------------
# 5. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("🛡️ FinGuard AI")
    st.subheader("Fraud Detection & Monitoring Dashboard")

    st.write(
        "Monitor transaction patterns, inspect fraud predictions "
        "and manage investigation cases."
    )

    if df is None:
        st.error("Dataset not found. Check the dataset path.")
        st.stop()

    total_transactions = len(df)

    fraud_count = (
        int(df["fraud"].sum())
        if "fraud" in df.columns else 0
    )

    legitimate_count = total_transactions - fraud_count

    fraud_rate = (
        fraud_count / total_transactions * 100
        if total_transactions else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{total_transactions:,}")
    col2.metric("Fraud Transactions", f"{fraud_count:,}")
    col3.metric("Legitimate Transactions", f"{legitimate_count:,}")
    col4.metric("Dataset Fraud Rate", f"{fraud_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Transaction Distribution")

        distribution = pd.DataFrame({
            "Transaction Type": ["Legitimate", "Fraud"],
            "Count": [legitimate_count, fraud_count]
        })

        fig = px.pie(
            distribution,
            names="Transaction Type",
            values="Count",
            hole=0.55,
            title="Dataset Transaction Classes"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Fraud by Transaction Type")

        if "type" in df.columns and "fraud" in df.columns:
            fraud_by_type = (
                df.groupby("type")["fraud"]
                .sum()
                .reset_index()
            )

            fig = px.bar(
                fraud_by_type,
                x="type",
                y="fraud",
                title="Observed Fraud Count by Transaction Type",
                labels={
                    "type": "Transaction Type",
                    "fraud": "Fraud Count"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("Transaction type or fraud column unavailable.")

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.caption(
        "These charts describe the labelled BankSim dataset. "
        "They are not live production monitoring statistics."
    )


# --------------------------------------------------
# 6. TRANSACTION ANALYSIS
# --------------------------------------------------

elif page == "Transaction Analysis":

    st.title("Transaction Analysis")

    transaction_id = st.number_input(
        "Enter Transaction ID (zero-based row position)",
        min_value=0,
        value=0,
        step=1
    )

    if st.button("Analyse Transaction", type="primary"):

        with st.spinner("Analysing transaction..."):

            prediction = api_post(
                "/predict",
                {"transaction_id": int(transaction_id)}
            )

            explanation = api_post(
                "/explain",
                {"transaction_id": int(transaction_id)}
            )

        if prediction:

            st.subheader("Prediction Result")

            st.json(prediction)

            # Try to display common response fields
            probability = prediction.get(
                "fraud_probability",
                prediction.get("probability")
            )

            if isinstance(probability, (int, float)):

                st.metric(
                    "Fraud Probability",
                    f"{probability:.2%}"
                )

                st.progress(
                    max(0.0, min(1.0, float(probability)))
                )

            prediction_label = str(
                prediction.get(
                    "prediction",
                    prediction.get("risk_level", "")
                )
            ).lower()

            if "fraud" in prediction_label:
                st.error("Fraud-related prediction returned by model.")
            elif prediction_label:
                st.success(f"Model result: {prediction_label}")

        if explanation:

            st.divider()
            st.subheader("SHAP Explanation")

            st.json(explanation)


# --------------------------------------------------
# 7. FRAUD INVESTIGATION
# --------------------------------------------------

elif page == "Fraud Investigation":

    st.title("Fraud Investigation")

    st.write(
        "Create an investigation case using a transaction "
        "identified by the fraud detection model."
    )

    transaction_id = st.number_input(
        "Transaction ID",
        min_value=0,
        value=0,
        step=1,
        key="investigation_transaction"
    )

    if st.button("Create Investigation Case", type="primary"):

        with st.spinner("Creating investigation..."):

            result = api_post(
                "/investigate",
                {"transaction_id": int(transaction_id)}
            )

        if result:

            st.success("Investigation request completed!")

            st.subheader("Investigation Details")
            st.json(result)


# --------------------------------------------------
# 8. INVESTIGATION CASES
# --------------------------------------------------

elif page == "Investigation Cases":

    st.title("Investigation Case Management")

    if st.button("Refresh Cases"):

        st.rerun()

    cases = api_get("/cases")

    if cases is not None:

        if isinstance(cases, dict):
            cases = cases.get("cases", [])

        if not isinstance(cases, list):
            st.error("Unexpected response format from /cases.")
            st.stop()

        if len(cases) == 0:

            st.info("No investigation cases found.")

        else:

            cases_df = pd.DataFrame(cases)

            st.metric("Total Investigation Cases", len(cases_df))

            st.dataframe(
                cases_df,
                use_container_width=True
            )

            st.divider()

            st.subheader("View Individual Case")

            case_options = [
                str(case.get("case_id"))
                for case in cases
                if case.get("case_id") is not None
            ]

            if case_options:

                selected_case = st.selectbox(
                    "Select Case ID",
                    case_options
                )

                if st.button("View Case Details"):

                    details = api_get(
                        f"/cases/{selected_case}"
                    )

                    if details:
                        st.json(details)

                st.divider()

                st.subheader("Add Analyst Note")

                note = st.text_area(
                    "Investigation note",
                    placeholder="Enter your investigation findings..."
                )

                if st.button("Save Analyst Note"):

                    if not note.strip():

                        st.warning("Please enter a note.")

                    else:

                        result = api_post(
                            f"/cases/{selected_case}/notes",
                            {"note": note.strip()}
                        )

                        if result:
                            st.success("Analyst note submitted!")
                            st.json(result)

            else:
                st.info("No case IDs available.")


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "FinGuard AI | XGBoost Fraud Detection | SHAP Explainability "
    "| FastAPI | PostgreSQL"
)

st.caption(
    "Academic demonstration using the synthetic BankSim dataset. "
    "Predictions are not verified financial decisions."
)
