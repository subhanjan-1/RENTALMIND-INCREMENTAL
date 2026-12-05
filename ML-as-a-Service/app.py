
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from predict import ChurnPredictionService


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RetailMind AI | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 1.5rem;
    }

    h1, h2, h3 {
        color: #172554;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HISTORICAL MODEL METRICS
# ============================================================

MODEL_METRICS = {
    "Day 1 - Logistic Regression": {
        "Accuracy": 73.81,
        "Precision": 50.43,
        "Recall": 78.34,
        "F1 Score": 61.36,
        "ROC-AUC": 84.15
    },

    "Day 2 - Decision Tree": {
        "Accuracy": 74.31,
        "Precision": 51.12,
        "Recall": 73.53,
        "F1 Score": 60.31,
        "ROC-AUC": 80.72
    },

    "Day 2 - Random Forest": {
        "Accuracy": 78.42,
        "Precision": 58.45,
        "Recall": 64.71,
        "F1 Score": 61.42,
        "ROC-AUC": 83.47
    },

    "Day 2 - SVM": {
        "Accuracy": 74.38,
        "Precision": 51.15,
        "Recall": 77.27,
        "F1 Score": 61.55,
        "ROC-AUC": 82.11
    },

    "Day 3 - Decision Tree Champion": {
        "Accuracy": 73.46,
        "Precision": 50.00,
        "Recall": 82.09,
        "F1 Score": 62.15,
        "ROC-AUC": 83.46
    },

    "Day 4 - Random Forest Engineered": {
        "Accuracy": 78.00,
        "Precision": 58.00,
        "Recall": 62.03,
        "F1 Score": 59.95,
        "ROC-AUC": 83.35
    },

    "Day 4 - Random Forest SelectKBest": {
        "Accuracy": 77.57,
        "Precision": 57.14,
        "Recall": 62.03,
        "F1 Score": 59.49,
        "ROC-AUC": 82.73
    },

    "Day 4 - XGBoost SelectKBest": {
        "Accuracy": 80.70,
        "Precision": 67.59,
        "Recall": 52.41,
        "F1 Score": 59.04,
        "ROC-AUC": 84.26
    }
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data
def find_model_files():
    """Find all trained joblib models inside Day folders."""

    model_files = []

    for folder in PROJECT_ROOT.glob("Day*"):
        if folder.is_dir():
            for model in folder.rglob("*.joblib"):
                model_files.append(model)

    # Include root-level model files, if any
    model_files.extend(PROJECT_ROOT.glob("*.joblib"))

    return sorted(set(model_files))


@st.cache_data
def find_customer_csv_files():
    """Find customer CSV files inside project folders."""

    csv_files = []

    for folder in PROJECT_ROOT.glob("Day*"):
        if folder.is_dir():
            for file in folder.rglob("*.csv"):
                if (
                    "new_customer" in file.name.lower()
                    or "newcustomer" in file.name.lower()
                ):
                    csv_files.append(file)

    for file in PROJECT_ROOT.glob("*.csv"):
        if (
            "new_customer" in file.name.lower()
            or "newcustomer" in file.name.lower()
        ):
            csv_files.append(file)

    return sorted(set(csv_files))


def clean_customer_data(df):
    """
    Clean customer data before sending it to the prediction pipeline.
    """

    df = df.copy()

    df.columns = df.columns.astype(str).str.strip()

    # Clean whitespace and empty strings
    for col in df.select_dtypes(include=["object", "string"]).columns:

        df[col] = df[col].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

        df[col] = df[col].replace(
            r"^\s*$",
            np.nan,
            regex=True
        )

    # Convert numerical columns
    numeric_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    return df


def get_prediction_value(result):
    """Extract prediction values from common prediction result formats."""

    if isinstance(result, dict):

        prediction = result.get(
            "prediction",
            result.get("predicted_churn", result.get("churn", None))
        )

        probability = result.get(
            "probability",
            result.get("churn_probability", result.get("prob", None))
        )

        risk = result.get(
            "risk_segment",
            result.get("risk", None)
        )

        return prediction, probability, risk

    if isinstance(result, (tuple, list, np.ndarray)):
        values = np.asarray(result).flatten()

        prediction = values[0] if len(values) > 0 else None
        probability = values[1] if len(values) > 1 else None

        return prediction, probability, None

    return result, None, None


def normalize_prediction(prediction):
    """Convert model prediction into readable churn labels."""

    if isinstance(prediction, str):

        value = prediction.strip().lower()

        if value in ["yes", "churn", "1", "true"]:
            return "Yes"

        if value in ["no", "not churn", "0", "false"]:
            return "No"

    try:
        return "Yes" if int(float(prediction)) == 1 else "No"
    except (ValueError, TypeError):
        return str(prediction)


def normalize_probability(probability):
    """Convert churn probability into percentage."""

    if probability is None:
        return np.nan

    try:
        probability = float(probability)

        if not np.isfinite(probability):
            return np.nan

        if 0 <= probability <= 1:
            return probability * 100

        return probability

    except (ValueError, TypeError):
        return np.nan


def calculate_risk(probability, existing_risk=None):
    """Assign risk segment based on churn probability."""

    if existing_risk is not None:
        return str(existing_risk)

    if pd.isna(probability):
        return "Unknown"

    if probability >= 70:
        return "High"

    elif probability >= 40:
        return "Medium"

    return "Low"




def run_predictions(model_path, customer_df, threshold=None):

    # Initialize the existing prediction service
    service = ChurnPredictionService(
        model_path=str(model_path),
        threshold=threshold
    )

    # Pass the COMPLETE customer DataFrame at once
    prediction_results = service.predict_with_input(
        customer_df.copy()
    )

    # Convert numeric predictions into readable labels
    prediction_results["Predicted Churn"] = (
        prediction_results["predicted_churn"]
        .apply(normalize_prediction)
    )

    # Convert probability from decimal to percentage
    prediction_results["Churn Probability (%)"] = (
        pd.to_numeric(
            prediction_results["churn_probability"],
            errors="coerce"
        ) * 100
    ).round(2)

    # Preserve risk segments generated by predict.py
    prediction_results["Risk Segment"] = (
        prediction_results["risk_segment"]
        .astype("string")
        .fillna("Unknown")
    )

    # Remove internal column names from final output
    prediction_results.drop(
        columns=[
            "predicted_churn",
            "churn_probability",
            "risk_segment"
        ],
        inplace=True
    )

    return prediction_results


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📊 RetailMind AI")

st.sidebar.caption(
    "Customer Churn Intelligence Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Model Performance",
        "Customer Predictions",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "RetailMind AI uses machine learning to identify "
    "customers who are likely to leave a business."
)


# ============================================================
# HEADER
# ============================================================

st.title("RetailMind AI")
st.subheader("Customer Intelligence & Churn Prediction")

st.markdown(
    "An integrated machine learning platform for customer "
    "churn prediction, model evaluation and risk analysis."
)

st.divider()


# ============================================================
# LOAD MODEL AND CSV FILES
# ============================================================

model_files = find_model_files()
csv_files = find_customer_csv_files()


# ============================================================
# DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.header("📈 Business Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Models Developed",
        len(MODEL_METRICS)
    )

    col2.metric(
        "Development Days",
        "4"
    )

    col3.metric(
        "Production Champion Recall",
        "82.09%"
    )

    st.divider()

    st.subheader("Model Performance Snapshot")

    metrics_df = pd.DataFrame.from_dict(
        MODEL_METRICS,
        orient="index"
    ).reset_index()

    metrics_df.rename(
        columns={"index": "Model"},
        inplace=True
    )

    best_accuracy = metrics_df.loc[
        metrics_df["Accuracy"].idxmax()
    ]

    best_recall = metrics_df.loc[
        metrics_df["Recall"].idxmax()
    ]

    best_auc = metrics_df.loc[
        metrics_df["ROC-AUC"].idxmax()
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Highest Accuracy",
        f"{best_accuracy['Accuracy']:.2f}%",
        best_accuracy["Model"]
    )

    c2.metric(
        "Highest Recall",
        f"{best_recall['Recall']:.2f}%",
        best_recall["Model"]
    )

    c3.metric(
        "Highest ROC-AUC",
        f"{best_auc['ROC-AUC']:.2f}%",
        best_auc["Model"]
    )

    st.subheader("Accuracy Across Development")

    fig = px.bar(
        metrics_df,
        x="Model",
        y="Accuracy",
        color="Accuracy",
        text="Accuracy",
        title="Model Accuracy Comparison",
        color_continuous_scale="Blues"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        xaxis_tickangle=-35,
        yaxis_range=[0, 100],
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "The Day 3 Decision Tree was retained as the production "
        "champion because it achieved the highest recorded "
        "cross-validation recall of 79.20%."
    )


# ============================================================
# MODEL PERFORMANCE PAGE
# ============================================================

elif page == "Model Performance":

    st.header("📊 Model Performance & Evaluation")

    st.write(
        "Compare the machine learning models developed "
        "throughout the RetailMind AI project."
    )

    metrics_df = pd.DataFrame.from_dict(
        MODEL_METRICS,
        orient="index"
    )

    metrics_df.index.name = "Model"
    metrics_df = metrics_df.reset_index()

    # --------------------------------------------------------
    # BEST METRICS
    # --------------------------------------------------------

    best_accuracy = metrics_df.loc[
        metrics_df["Accuracy"].idxmax()
    ]

    best_precision = metrics_df.loc[
        metrics_df["Precision"].idxmax()
    ]

    best_recall = metrics_df.loc[
        metrics_df["Recall"].idxmax()
    ]

    best_f1 = metrics_df.loc[
        metrics_df["F1 Score"].idxmax()
    ]

    best_auc = metrics_df.loc[
        metrics_df["ROC-AUC"].idxmax()
    ]

    st.subheader("Best Recorded Results")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Accuracy",
        f"{best_accuracy['Accuracy']:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{best_precision['Precision']:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{best_recall['Recall']:.2f}%"
    )

    c4.metric(
        "F1 Score",
        f"{best_f1['F1 Score']:.2f}%"
    )

    c5.metric(
        "ROC-AUC",
        f"{best_auc['ROC-AUC']:.2f}%"
    )

    st.divider()

    # --------------------------------------------------------
    # COMPLETE COMPARISON TABLE
    # --------------------------------------------------------

    st.subheader("Complete Model Comparison")

    st.dataframe(
        metrics_df.style.format({
            "Accuracy": "{:.2f}%",
            "Precision": "{:.2f}%",
            "Recall": "{:.2f}%",
            "F1 Score": "{:.2f}%",
            "ROC-AUC": "{:.2f}%"
        }).highlight_max(
            subset=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC"
            ],
            color="lightgreen"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------------
    # METRIC COMPARISON CHART
    # --------------------------------------------------------

    st.subheader("Compare Models by Metric")

    selected_metric = st.selectbox(
        "Select evaluation metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]
    )

    chart_df = metrics_df.sort_values(
        by=selected_metric,
        ascending=True
    )

    fig = px.bar(
        chart_df,
        x=selected_metric,
        y="Model",
        orientation="h",
        text=selected_metric,
        color=selected_metric,
        color_continuous_scale="Blues",
        title=f"{selected_metric} Comparison"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        height=550,
        xaxis_range=[0, 105]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # ALL METRICS COMPARISON
    # --------------------------------------------------------

    st.subheader("Overall Performance Comparison")

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    fig = go.Figure()

    for metric in metric_columns:

        fig.add_trace(
            go.Bar(
                name=metric,
                x=metrics_df["Model"],
                y=metrics_df[metric]
            )
        )

    fig.update_layout(
        barmode="group",
        height=550,
        yaxis_title="Score (%)",
        yaxis_range=[0, 100],
        xaxis_tickangle=-35,
        title="Comparison of All Evaluation Metrics"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------------
    # INDIVIDUAL MODEL METRICS
    # --------------------------------------------------------

    st.subheader("Individual Model Analysis")

    selected_model = st.selectbox(
        "Choose a model",
        metrics_df["Model"].tolist()
    )

    selected_result = metrics_df[
        metrics_df["Model"] == selected_model
    ].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Accuracy",
        f"{selected_result['Accuracy']:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{selected_result['Precision']:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{selected_result['Recall']:.2f}%"
    )

    c4.metric(
        "F1 Score",
        f"{selected_result['F1 Score']:.2f}%"
    )

    c5.metric(
        "ROC-AUC",
        f"{selected_result['ROC-AUC']:.2f}%"
    )

    # --------------------------------------------------------
    # CHAMPION MODEL INFORMATION
    # --------------------------------------------------------

    st.divider()

    st.subheader("🏆 Production Champion")

    st.markdown("""
    **Day 3 - Decision Tree Champion**

    - Test Recall: 82.09%
    - Cross-validation Recall: 79.20%
    - Test Accuracy: 73.46%
    - Test F1 Score: 62.15%
    - Test ROC-AUC: 83.46%

    The model was retained as the production champion based on
    its cross-validation recall performance. For churn detection,
    recall is particularly important because it measures how many
    actual churners the model successfully identifies.
    """)

    st.caption(
        "These are recorded experiment results. "
        "They are not dynamically recalculated from the selected model file."
    )


# ============================================================
# CUSTOMER PREDICTIONS PAGE
# ============================================================

elif page == "Customer Predictions":

    st.header("🔍 Customer Churn Prediction")

    st.write(
        "Select a trained model and provide customer data "
        "to generate churn predictions."
    )

    # --------------------------------------------------------
    # MODEL SELECTION
    # --------------------------------------------------------

    st.subheader("1. Select Machine Learning Model")

    if not model_files:

        st.error(
            "No .joblib models found. Please check your Day folders."
        )

        st.stop()

    model_options = {
        str(path.relative_to(PROJECT_ROOT)): path
        for path in model_files
    }

    selected_model_name = st.selectbox(
        "Choose a trained model",
        list(model_options.keys())
    )

    selected_model_path = model_options[
        selected_model_name
    ]

    st.success(
        f"Selected model: {selected_model_name}"
    )

    # --------------------------------------------------------
    # CSV SELECTION
    # --------------------------------------------------------

    st.divider()

    st.subheader("2. Upload or Select Customer Dataset")

    csv_source = st.radio(
        "Choose CSV source",
        [
            "Project CSV",
            "Upload CSV"
        ],
        horizontal=True
    )

    customer_df = None

    if csv_source == "Project CSV":

        if csv_files:

            csv_options = {
                str(path.relative_to(PROJECT_ROOT)): path
                for path in csv_files
            }

            selected_csv = st.selectbox(
                "Select customer CSV",
                list(csv_options.keys())
            )

            try:

                customer_df = pd.read_csv(
                    csv_options[selected_csv]
                )

            except Exception as error:

                st.error(
                    f"Unable to read CSV: {error}"
                )

        else:

            st.warning(
                "No new_customer CSV files found. "
                "Please upload a CSV instead."
            )

    else:

        uploaded_file = st.file_uploader(
            "Upload customer CSV",
            type=["csv"]
        )

        if uploaded_file is not None:

            try:

                customer_df = pd.read_csv(
                    uploaded_file
                )

            except Exception as error:

                st.error(
                    f"Unable to read uploaded CSV: {error}"
                )

    if customer_df is None:
        st.info(
            "Select a CSV file to continue."
        )
        st.stop()

    # --------------------------------------------------------
    # DATA CLEANING
    # --------------------------------------------------------

    customer_df = clean_customer_data(
        customer_df
    )

    # --------------------------------------------------------
    # DATA PREVIEW
    # --------------------------------------------------------

    st.divider()

    st.subheader("3. Customer Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        len(customer_df)
    )

    col2.metric(
        "Total Features",
        len(customer_df.columns)
    )

    col3.metric(
        "Missing Values",
        int(customer_df.isna().sum().sum())
    )

    st.subheader("Customer Data Preview")

    st.dataframe(
        customer_df.head(100),
        use_container_width=True
    )

    # --------------------------------------------------------
    # DATA ANALYSIS
    # --------------------------------------------------------

    st.subheader("Customer Data Analysis")

    numeric_columns = customer_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = customer_df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if numeric_columns:

        selected_column = st.selectbox(
            "Select numerical feature",
            numeric_columns
        )

        fig = px.histogram(
            customer_df,
            x=selected_column,
            title=f"Distribution of {selected_column}",
            color_discrete_sequence=["#2563eb"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if categorical_columns:

        selected_category = st.selectbox(
            "Select categorical feature",
            categorical_columns
        )

        category_counts = (
            customer_df[selected_category]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            selected_category,
            "Count"
        ]

        fig = px.bar(
            category_counts,
            x=selected_category,
            y="Count",
            title=f"{selected_category} Distribution",
            color="Count"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------------------
    # RUN PREDICTIONS
    # --------------------------------------------------------

    st.divider()

    st.subheader("4. Generate Churn Predictions")

    st.warning(
        "Make sure the uploaded CSV contains the same input "
        "features expected by the selected model. "
        "Do not include the target Churn column."
    )

    if st.button(
        "🚀 Run Churn Prediction",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Analyzing customers and generating predictions..."
            ):

                prediction_results = run_predictions(
                    selected_model_path,
                    customer_df
                )

            st.session_state["prediction_results"] = (
                prediction_results
            )

            st.session_state["prediction_model"] = (
                selected_model_name
            )

            st.success(
                "Customer churn predictions generated successfully!"
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.exception(error)

    # --------------------------------------------------------
    # DISPLAY PREDICTION RESULTS
    # --------------------------------------------------------

    if "prediction_results" in st.session_state:

        prediction_results = st.session_state[
            "prediction_results"
        ]

        st.divider()

        st.subheader("5. Prediction Results")

        total_customers = len(prediction_results)

        churn_count = (
            prediction_results["Predicted Churn"] == "Yes"
        ).sum()

        non_churn_count = (
            prediction_results["Predicted Churn"] == "No"
        ).sum()

        churn_percentage = (
            churn_count / total_customers * 100
            if total_customers > 0
            else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Customers",
            total_customers
        )

        col2.metric(
            "Predicted Churners",
            int(churn_count)
        )

        col3.metric(
            "Predicted Retained",
            int(non_churn_count)
        )

        col4.metric(
            "Churn Rate",
            f"{churn_percentage:.2f}%"
        )

        # ----------------------------------------------------
        # RISK DISTRIBUTION
        # ----------------------------------------------------

        st.subheader("Customer Risk Distribution")

        risk_counts = (
            prediction_results["Risk Segment"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High", "Unknown"],
                fill_value=0
            )
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Segment",
            "Customers"
        ]

        fig = px.pie(
            risk_counts,
            names="Risk Segment",
            values="Customers",
            hole=0.45,
            title="Customer Churn Risk Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ----------------------------------------------------
        # PROBABILITY DISTRIBUTION
        # ----------------------------------------------------

        st.subheader("Churn Probability Distribution")

        valid_probabilities = prediction_results[
            "Churn Probability (%)"
        ].dropna()

        if not valid_probabilities.empty:

            fig = px.histogram(
                valid_probabilities,
                nbins=20,
                title="Customer Churn Probability",
                labels={
                    "value": "Churn Probability (%)"
                }
            )

            fig.update_layout(
                xaxis_title="Churn Probability (%)",
                yaxis_title="Number of Customers"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "The prediction service did not return "
                "churn probabilities."
            )

        # ----------------------------------------------------
        # PREDICTION TABLE
        # ----------------------------------------------------

        st.subheader("Detailed Customer Predictions")

        st.dataframe(
            prediction_results,
            use_container_width=True
        )

        # ----------------------------------------------------
        # DOWNLOAD RESULTS
        # ----------------------------------------------------

        csv_data = prediction_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Results",
            data=csv_data,
            file_name="retailmind_churn_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# ABOUT PROJECT PAGE
# ============================================================

elif page == "About Project":

    st.header("About RetailMind AI")

    st.markdown("""
    ### Project Overview

    RetailMind AI is an integrated customer intelligence platform
    designed to predict customer churn using machine learning.

    ### Core Capabilities

    - Customer churn prediction
    - Multiple machine learning model evaluation
    - Feature engineering
    - Model comparison and selection
    - Customer risk segmentation
    - Batch customer prediction through CSV files
    - Interactive data visualization

    ### Development Roadmap

    | Day | Development Focus |
    |---|---|
    | Day 1 | Baseline Logistic Regression |
    | Day 2 | Multiple Machine Learning Models |
    | Day 3 | Hyperparameter Tuning and Champion Selection |
    | Day 4 | Feature Engineering and Ensemble Models |

    ### Technology Stack

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Streamlit
    - Plotly
    - Joblib

    ### Production Champion

    Day 3 Decision Tree was selected based on its
    cross-validation recall performance of 79.20%.
    """)
    
    st.divider()

    st.caption(
        "RetailMind AI | Customer Intelligence Platform"
    )
