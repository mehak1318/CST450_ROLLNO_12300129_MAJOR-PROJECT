import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# ================= PROFESSIONAL COLOUR PALETTE =================

CHART_COLORS = [
    "#6484A6",
    "#83A99A",
    "#A69BBF",
    "#D6B579",
    "#C98B8B"
]
CHURN_COLORS = {
    "Yes": "#C98B8B",
    "No": "#83A99A"
}

RISK_COLORS = {
    "Low Risk": "#83A99A",
    "Medium Risk": "#D6B579",
    "High Risk": "#C98B8B"
}
# Page Configuration
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

df = load_data()
# ================= SIDEBAR NAVIGATION =================

st.sidebar.title("Churn Analytics")

st.sidebar.caption("BUSINESS INTELLIGENCE PLATFORM")

st.sidebar.markdown("---")

if "navigation" not in st.session_state:
    st.session_state.navigation = "Home"

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Home",
        "Business Dashboard",
        "Data Analysis",
        "Model Performance",
        "Customer Churn Prediction",
        "Revenue Analysis",
        "Retention Strategies",
        "About Project"
    ],
    key="navigation"
)

st.sidebar.markdown("---")

st.sidebar.caption("MODEL INFORMATION")

st.sidebar.markdown("**Logistic Regression**")

st.sidebar.metric("Model Accuracy", "80.55%")

st.sidebar.markdown(":green[● Model Ready]")

st.sidebar.markdown("---")

st.sidebar.caption("Customer Intelligence System")

st.sidebar.caption("Version 1.0")

# ================= HOME PAGE =================

if page == "Home":

    # Welcome Banner

    st.caption("BUSINESS INTELLIGENCE | PREDICTIVE ANALYTICS")

    with st.container(border=True):

        st.title(
            "Customer Churn Prediction & Business Analytics"
        )

        st.subheader(
            ":blue[Predict. Analyze. Retain.]"
        )

        st.write("""
        Transform customer data into meaningful business
        insights using Machine Learning, predictive analytics
        and intelligent customer retention strategies.
        """)

    st.write("")

    # KPI Cards

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        with st.container(border=True):

            st.markdown(":blue[Total Customers]")

            st.metric(
                "Customer Records",
                f"{len(df):,}"
            )

    with col2:
        with st.container(border=True):

            st.markdown(":violet[Machine Learning]")

            st.metric("Model Accuracy", "80.55%")

    with col3:
        with st.container(border=True):

            st.markdown(":red[Customer Churn]")

            churn_rate = (
                df["Churn"].eq("Yes").mean() * 100
            )

            st.metric(
                "Churn Rate",
                f"{churn_rate:.2f}%"
            )

    with col4:
        with st.container(border=True):

            st.markdown(":green[Customer Retention]")

            retention_rate = (
                df["Churn"].eq("No").mean() * 100
            )

            st.metric(
                "Retention Rate",
                f"{retention_rate:.2f}%"
            )

    st.markdown("---")

    # Platform Features

    st.subheader("Explore Platform Features")

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown("### 📊 Business Analytics")

            st.write("""
            Explore customer behavior, churn patterns
            and important business performance indicators.
            """)

        with st.container(border=True):

            st.markdown("### 🤖 Live Prediction")

            st.write("""
            Predict customer churn probability using
            a trained Machine Learning model.
            """)

    with col2:

        with st.container(border=True):

            st.markdown("### 📈 Data Analysis")

            st.write("""
            Discover customer trends through interactive
            charts and analytical visualizations.
            """)

        with st.container(border=True):

            st.markdown("### 💰 Revenue Analysis")

            st.write("""
            Analyze estimated revenue loss and
            potential financial risks.
            """)

    with col3:

        with st.container(border=True):

            st.markdown("### ⚙ Model Performance")

            st.write("""
            Compare four Machine Learning models
            using different evaluation metrics.
            """)

        with st.container(border=True):

            st.markdown("### 🎯 Customer Retention")

            st.write("""
            Identify at-risk customers and explore
            recommended retention strategies.
            """)

    st.markdown("---")
        # Home Page Navigation Buttons

    def navigate_to(selected_page):
        st.session_state.navigation = selected_page

    col1, col2 = st.columns(2)

    with col1:
        st.button(
            "Explore Business Dashboard",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Business Dashboard",)
        )

    with col2:
        st.button(
            "Predict Customer Churn",
            use_container_width=True,
            on_click=navigate_to,
            args=("Customer Churn Prediction",)
        )

    # Project Objectives

    st.subheader("Project Objectives")

    with st.container(border=True):

        st.markdown("""
        - Understand customer behavior and churn patterns.
        - Identify customers with high churn probability.
        - Predict churn using Machine Learning.
        - Analyze estimated revenue loss and financial risk.
        - Support customer retention decisions.
        - Provide interactive business intelligence insights.
        """)

    st.markdown("---")

    # Footer

    st.caption(
        "Customer Churn Prediction & Business Analytics"
        " | Powered by Python, Machine Learning and Streamlit"
    )

# ================= BUSINESS DASHBOARD =================

elif page == "Business Dashboard":

    st.title("📊 Business Dashboard")

    total_customers = len(df)

    churned_customers = (df["Churn"] == "Yes").sum()

    retained_customers = (df["Churn"] == "No").sum()

    churn_rate = churned_customers / total_customers * 100

    retention_rate = retained_customers / total_customers * 100
        # Professional KPI Cards

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        with st.container(border=True):
            st.markdown(":blue[**CUSTOMER BASE**]")
            st.metric(
                "Total Customers",
                f"{total_customers:,}"
            )

    with col2:
        with st.container(border=True):
            st.markdown(":red[**CUSTOMER LOSS**]")
            st.metric(
                "Churned Customers",
                f"{churned_customers:,}"
            )

    with col3:
        with st.container(border=True):
            st.markdown(":orange[**CHURN ANALYSIS**]")
            st.metric(
                "Churn Rate",
                f"{churn_rate:.2f}%"
            )

    with col4:
        with st.container(border=True):
            st.markdown(":green[**RETENTION**]")
            st.metric(
                "Retention Rate",
                f"{retention_rate:.2f}%"
            )

        # Professional Charts

    col1, col2 = st.columns(2)

    # Churn Distribution Chart

    with col1:

        churn_data = df["Churn"].value_counts().reset_index()

        churn_data.columns = ["Churn", "Customers"]

        fig = px.pie(
            churn_data,
            names="Churn",
            values="Customers",
            title="Customer Churn Distribution",
            hole=0.5,
            color="Churn",
            color_discrete_map={
                "Yes": "#C98B8B",
                "No": "#83A99A"
            }
        )

        st.plotly_chart(fig, use_container_width=True, key="business_churn_pie")

    # Contract-wise Churn Chart

    with col2:

        contract_data = df.groupby("Contract")["Churn"].apply(
            lambda x: (x == "Yes").mean() * 100
        ).reset_index()

        contract_data.columns = ["Contract", "Churn Rate"]

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Churn Rate",
            color="Contract",
            title="Contract-wise Churn Rate",
            text_auto=".2f",
            color_discrete_map={
                "Month-to-month": "#C98B8B",
                "One year": "#D6B579",
                "Two year": "#83A99A"
            }
        )

        fig.update_layout(
            showlegend=False,
            height=400,
            bargap=0.35
        )

        fig.update_traces(
            textposition="outside",
            texttemplate="%{y:.2f}%"
        )
        st.plotly_chart(fig, use_container_width=True, key="business_contract_bar")
    st.markdown("---")

    st.subheader("Key Business Insights")

    st.warning(
        "Month-to-month customers have the highest churn rate."
    )

    st.info(
        "New customers require greater attention to improve retention."
    )

    st.success(
        "Long-term contract customers have lower observed churn rates."
    )

# ================= DATA ANALYSIS =================

elif page == "Data Analysis":

    st.title("📈 Exploratory Data Analysis")

    st.write(
        "Explore customer behavior and identify "
        "major factors associated with customer churn."
    )

    st.markdown("---")

    # Dataset Overview

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))

    col2.metric("Total Columns", df.shape[1])

    col3.metric("Duplicate Records", df.duplicated().sum())

    st.markdown("---")

    # Interactive Filters

    st.subheader("Customer Filters")

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox(
            "Select Gender",
            ["All"] + sorted(df["gender"].unique().tolist())
        )

    with col2:

        contract = st.selectbox(
            "Select Contract",
            ["All"] + sorted(df["Contract"].unique().tolist())
        )

    with col3:

        internet = st.selectbox(
            "Select Internet Service",
            ["All"] + sorted(df["InternetService"].unique().tolist())
        )

    filtered_df = df.copy()

    if gender != "All":
        filtered_df = filtered_df[
            filtered_df["gender"] == gender
        ]

    if contract != "All":
        filtered_df = filtered_df[
            filtered_df["Contract"] == contract
        ]

    if internet != "All":
        filtered_df = filtered_df[
            filtered_df["InternetService"] == internet
        ]

    st.metric("Filtered Customers", len(filtered_df))

    st.markdown("---")

    if filtered_df.empty:

        st.warning("No customers match the selected filters.")

    else:

        # Customer Demographics

        st.subheader("Customer Demographics Analysis")

        col1, col2 = st.columns(2)

        with col1:

            fig = px.histogram(
                filtered_df,
                x="gender",
                color="Churn",
                barmode="group",
                title="Gender-wise Customer Churn",
                color_discrete_map={"Yes": "#C98B8B", "No": "#83A99A"}     
            )
            
            st.plotly_chart(fig, use_container_width=True)

        with col2:

            senior_data = filtered_df.copy()

            senior_data["SeniorCitizen"] = (
                senior_data["SeniorCitizen"].map(
                    {0: "No", 1: "Yes"}
                )
            )

            fig = px.histogram(
                senior_data,
                x="SeniorCitizen",
                color="Churn",
                barmode="group",
                title="Senior Citizen-wise Churn",
                color_discrete_map={
                    "Yes": "#C98B8B",
                    "No": "#83A99A"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # Service Analysis

        st.subheader("Customer Service Analysis")

        col1, col2 = st.columns(2)

        with col1:

            fig = px.histogram(
                filtered_df,
                x="InternetService",
                color="Churn",
                barmode="group",
                title="Internet Service-wise Churn",
                color_discrete_map={
                    "Yes": "#C98B8B",
                    "No": "#83A99A"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            fig = px.histogram(
                filtered_df,
                x="PaymentMethod",
                color="Churn",
                barmode="group",
                title="Payment Method-wise Churn",
                color_discrete_map={
                    "Yes": "#C98B8B",
                    "No": "#83A99A"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # Tenure and Monthly Charges Analysis

        st.subheader("Customer Tenure and Charges Analysis")

        col1, col2 = st.columns(2)

        with col1:

            fig = px.box(
                filtered_df,
                x="Churn",
                y="tenure",
                color="Churn",
                title="Tenure Distribution by Churn",
                color_discrete_map={
                    "Yes": "#C98B8B",
                    "No": "#83A99A"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            fig = px.box(
                filtered_df,
                x="Churn",
                y="MonthlyCharges",
                color="Churn",
                title="Monthly Charges by Churn",
                color_discrete_map={
                    "Yes": "#C98B8B",
                    "No": "#83A99A"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # Customer Segmentation

        st.subheader("Customer Segmentation Analysis")

        segment_df = filtered_df.copy()

        segment_df["Customer_Segment"] = pd.cut(
            segment_df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=[
                "New Customers",
                "Regular Customers",
                "Established Customers",
                "Long-term Customers"
            ]
        )

        segment_analysis = segment_df.groupby(
            "Customer_Segment",
            observed=True
        )["Churn"].apply(
            lambda x: (x == "Yes").mean() * 100
        ).reset_index()

        segment_analysis.columns = [
            "Customer Segment",
            "Churn Rate"
        ]

        fig = px.bar(
            segment_analysis,
            x="Customer Segment",
            y="Churn Rate",
            color="Customer Segment",
            title="Customer Segment-wise Churn Rate",
            text_auto=".2f",
            color_discrete_sequence=[
                "#C98B8B",
                "#F59E0B",
                "#3B82F6",
                "#83A99A"
            ]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # Dataset Preview

        st.subheader("Customer Dataset Preview")

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        # Download Filtered Dataset

        st.download_button(
            label="Download Filtered Dataset",
            data=filtered_df.to_csv(index=False),
            file_name="filtered_customer_data.csv",
            mime="text/csv"
        )

# ================= MODEL PERFORMANCE =================

elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    st.write(
        "Compare the performance of four Machine Learning "
        "models used for customer churn prediction."
    )

    st.markdown("---")

    # Model Performance Data

    model_results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "SVM"
        ],

        "Accuracy": [0.8055, 0.7253, 0.7821, 0.7906],

        "Precision": [0.6572, 0.4834, 0.6159, 0.6386],

        "Recall": [0.5588, 0.5053, 0.4759, 0.4866],

        "F1-Score": [0.6040, 0.4941, 0.5370, 0.5524],

        "ROC-AUC": [0.8419, 0.6549, 0.8176, 0.7932],

        "CV Accuracy": [0.8026, 0.7299, 0.7843, 0.8051],

        "CV Standard Deviation": [
            0.0120, 0.0040, 0.0098, 0.0074
        ]
    })

    # Model Performance KPIs

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Models Trained", 4)

    col2.metric("Best Test Accuracy", "80.55%")

    col3.metric("Best ROC-AUC", "84.19%")

    col4.metric("Cross-Validation Folds", 5)

    st.markdown("---")

    # Model Comparison Table

    st.subheader("Machine Learning Models Comparison")

    st.dataframe(
        model_results.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # Interactive Metric Selection

    st.subheader("Interactive Model Performance Comparison")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
            "CV Accuracy"
        ]
    )

    fig = px.bar(
        model_results,
        x="Model",
        y=selected_metric,
        color="Model",
        title=f"Model Comparison Based on {selected_metric}",
        text_auto=".4f",
        color_discrete_sequence=[
            "#6366F1",
            "#C98B8B",
            "#83A99A",
            "#F59E0B"
        ]
    )

    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ROC-AUC and Cross-Validation Comparison

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            model_results,
            x="Model",
            y="ROC-AUC",
            color="Model",
            title="ROC-AUC Score Comparison",
            text_auto=".4f"
        )

        fig.update_yaxes(range=[0, 1])

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            model_results,
            x="Model",
            y="CV Accuracy",
            error_y="CV Standard Deviation",
            color="Model",
            title="5-Fold Cross-Validation Comparison",
            text_auto=".4f"
        )

        fig.update_yaxes(range=[0, 1])

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Best Model Selection

    st.subheader("🏆 Selected Machine Learning Model")

    st.success("Logistic Regression")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "80.55%")

    col2.metric("F1-Score", "60.40%")

    col3.metric("ROC-AUC", "84.19%")

    st.subheader("Why Logistic Regression?")

    st.markdown("""
    - Highest test accuracy among the four models.
    - Highest precision and recall.
    - Highest F1-score.
    - Highest ROC-AUC score.
    - Easy to interpret and computationally efficient.
    - Suitable for binary classification problems.
    """)

    st.info(
        "SVM achieved slightly higher cross-validation "
        "accuracy, but Logistic Regression performed "
        "better across the reported test evaluation metrics."
    )

    st.markdown("---")

    # Download Model Performance Report

    st.download_button(
        label="Download Model Performance Report",
        data=model_results.to_csv(index=False),
        file_name="model_performance_report.csv",
        mime="text/csv"
    )

# ================= CHURN PREDICTION =================

elif page == "Customer Churn Prediction":

    st.title("🤖 Live Customer Churn Prediction")

    st.write(
        "Enter customer details to predict churn probability "
        "and identify potential business risks."
    )

    # Load Trained Machine Learning Model

    @st.cache_resource
    def load_model():
        return joblib.load("churn_model.pkl")

    churn_model = load_model()

    st.markdown("---")

    with st.form("prediction_form"):

        # Customer Personal Information

        st.subheader("1. Customer Personal Information")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

        with col2:
            senior = st.selectbox(
                "Senior Citizen", ["No", "Yes"]
            )

        with col3:
            partner = st.selectbox(
                "Partner", ["No", "Yes"]
            )

        with col4:
            dependents = st.selectbox(
                "Dependents", ["No", "Yes"]
            )

        st.markdown("---")

        # Customer Account Information

        st.subheader("2. Customer Account Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        with col2:
            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"]
            )

        with col3:
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        st.markdown("---")

        # Customer Services

        st.subheader("3. Customer Services")

        col1, col2, col3 = st.columns(3)

        with col1:
            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

        with col2:
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes"]
            )

        with col3:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            online_security = st.selectbox(
                "Online Security", ["No", "Yes"]
            )

            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes"]
            )

        with col2:
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes"]
            )

            tech_support = st.selectbox(
                "Technical Support", ["No", "Yes"]
            )

        with col3:
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes"]
            )

        st.markdown("---")

        # Customer Financial Information

        st.subheader("4. Customer Financial Information")

        col1, col2 = st.columns(2)

        with col1:
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

        with col2:
            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0,
                step=1.0
            )

        predict_button = st.form_submit_button(
            "Predict Customer Churn",
            type="primary",
            use_container_width=True
        )

    # Generate Live Prediction

    if predict_button:

        # Handle Service Dependencies

        if phone == "No":
            multiple_lines = "No phone service"

        if internet == "No":
            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

        # Prepare Customer Input

        customer_data = pd.DataFrame({

            "gender": [gender],

            "SeniorCitizen": [
                1 if senior == "Yes" else 0
            ],

            "Partner": [partner],

            "Dependents": [dependents],

            "tenure": [tenure],

            "PhoneService": [phone],

            "MultipleLines": [multiple_lines],

            "InternetService": [internet],

            "OnlineSecurity": [online_security],

            "OnlineBackup": [online_backup],

            "DeviceProtection": [device_protection],

            "TechSupport": [tech_support],

            "StreamingTV": [streaming_tv],

            "StreamingMovies": [streaming_movies],

            "Contract": [contract],

            "PaperlessBilling": [paperless],

            "PaymentMethod": [payment],

            "MonthlyCharges": [monthly_charges],

            "TotalCharges": [total_charges]
        })

        # Match Model Feature Order

        customer_data = customer_data[
            churn_model.feature_names_in_
        ]

        # Machine Learning Prediction

        prediction = churn_model.predict(
            customer_data
        )[0]

        churn_probability = churn_model.predict_proba(
            customer_data
        )[0][1]

        retention_probability = 1 - churn_probability

        # Risk Classification

        if churn_probability <= 0.30:

            risk_level = "Low Risk"

            strategy = (
                "Loyalty rewards and regular engagement"
            )

        elif churn_probability <= 0.60:

            risk_level = "Medium Risk"

            strategy = (
                "Personalized discounts and feedback"
            )

        else:

            risk_level = "High Risk"

            strategy = (
                "Priority support and special retention offers"
            )

        # Estimated Revenue Risk

        revenue_risk = (
            monthly_charges * churn_probability
        )

        st.markdown("---")

        st.subheader("📊 Live Prediction Results")

        if prediction == 1:

            st.error("Customer is likely to churn.")

        else:

            st.success("Customer is likely to stay.")

        # Prediction KPIs

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

        col2.metric(
            "Retention Probability",
            f"{retention_probability * 100:.2f}%"
        )

        col3.metric(
            "Customer Risk Level",
            risk_level
        )

        st.progress(float(churn_probability))

        # Probability Visualization

        probability_data = pd.DataFrame({

            "Prediction": ["Churn", "Retention"],

            "Probability": [
                churn_probability * 100,
                retention_probability * 100
            ]
        })

        fig = px.pie(
            probability_data,
            names="Prediction",
            values="Probability",
            hole=0.55,
            title="Customer Churn Probability",
            color="Prediction",
            color_discrete_map={
                "Churn": "#C98B8B",
                "Retention": "#83A99A"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("---")

        # Business Risk Analysis

        st.subheader("💰 Business Risk Analysis")

        col1, col2 = st.columns(2)

        col1.metric(
            "Monthly Charges",
            f"{monthly_charges:.2f}"
        )

        col2.metric(
            "Estimated Revenue at Risk",
            f"{revenue_risk:.2f}"
        )

        # Retention Recommendation

        st.subheader("🎯 Recommended Retention Strategy")

        if risk_level == "High Risk":

            st.error(strategy)

        elif risk_level == "Medium Risk":

            st.warning(strategy)

        else:

            st.success(strategy)

        st.caption(
            "Predictions and revenue risk are model-based "
            "estimates, not guaranteed future outcomes."
        )
# ================= REVENUE ANALYSIS =================

elif page == "Revenue Analysis":

    st.title("💰 Revenue Loss and Risk Analysis")

    st.write(
        "Analyze the financial impact of customer churn "
        "and identify potential revenue risks."
    )

    # Revenue Calculations

    total_revenue = df["MonthlyCharges"].sum()

    retained_revenue = df.loc[
        df["Churn"] == "No", "MonthlyCharges"
    ].sum()

    monthly_loss = df.loc[
        df["Churn"] == "Yes", "MonthlyCharges"
    ].sum()

    annual_loss = monthly_loss * 12

    loss_percentage = (
        monthly_loss / total_revenue
    ) * 100

    # Revenue KPIs

    st.subheader("Revenue Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Monthly Charges",
        f"{total_revenue:,.2f}"
    )

    col2.metric(
        "Retained Customer Revenue",
        f"{retained_revenue:,.2f}"
    )

    col3.metric(
        "Estimated Monthly Revenue Loss",
        f"{monthly_loss:,.2f}"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Estimated Annual Revenue Loss",
        f"{annual_loss:,.2f}"
    )

    col2.metric(
        "Revenue Loss Percentage",
        f"{loss_percentage:.2f}%"
    )

    st.markdown("---")

    # Revenue Distribution

    st.subheader("Revenue Loss Analysis")

    revenue_data = pd.DataFrame({

        "Revenue Category": [
            "Retained Revenue",
            "Estimated Revenue Loss"
        ],

        "Amount": [
            retained_revenue,
            monthly_loss
        ]
    })

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            revenue_data,
            names="Revenue Category",
            values="Amount",
            hole=0.5,
            title="Revenue Distribution",
            color="Revenue Category",
            color_discrete_map={
                "Retained Revenue": "#83A99A",
                "Estimated Revenue Loss": "#C98B8B"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            revenue_data,
            x="Revenue Category",
            y="Amount",
            color="Revenue Category",
            title="Revenue Loss Comparison",
            text_auto=".2f",
            color_discrete_map={
                "Retained Revenue": "#83A99A",
                "Estimated Revenue Loss": "#C98B8B"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Revenue loss is estimated using monthly charges "
        "of churned customers. Annual estimates assume "
        "unchanged monthly charges for 12 months."
    )

    st.markdown("---")

    # Load Customer Retention Report

    risk_df = pd.read_csv(
        "customer_retention_report.csv"
    )

    st.subheader("Predictive Revenue Risk Analysis")

    total_risk = risk_df["Revenue_At_Risk"].sum()

    high_risk = (
        risk_df["Risk_Level"] == "High Risk"
    ).sum()

    medium_risk = (
        risk_df["Risk_Level"] == "Medium Risk"
    ).sum()

    low_risk = (
        risk_df["Risk_Level"] == "Low Risk"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Estimated Revenue at Risk",
        f"{total_risk:,.2f}"
    )

    col2.metric("High-Risk Customers", high_risk)

    col3.metric("Medium-Risk Customers", medium_risk)

    col4.metric("Low-Risk Customers", low_risk)

    st.markdown("---")

    # Risk Level Analysis

    risk_summary = risk_df.groupby(
        "Risk_Level"
    ).agg(
        Total_Customers=("customerID", "count"),
        Estimated_Revenue_Risk=("Revenue_At_Risk", "sum")
    ).reset_index()

    risk_colors = {
        "Low Risk": "#83A99A",
        "Medium Risk": "#F59E0B",
        "High Risk": "#C98B8B"
    }

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            risk_summary,
            x="Risk_Level",
            y="Total_Customers",
            color="Risk_Level",
            title="Customer Risk Distribution",
            text_auto=True,
            color_discrete_map=risk_colors
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            risk_summary,
            x="Risk_Level",
            y="Estimated_Revenue_Risk",
            color="Risk_Level",
            title="Revenue Risk by Customer Category",
            text_auto=".2f",
            color_discrete_map=risk_colors
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Revenue Risk Summary")

    st.dataframe(
        risk_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # Business Insights

    st.subheader("Key Financial Insights")

    st.warning(
        "Customer churn represents a significant "
        "potential revenue loss for the company."
    )

    st.error(
        "High-risk customers require priority "
        "retention strategies."
    )

    st.info(
        "Medium-risk customers represent the largest "
        "combined estimated revenue risk in this dataset."
    )

    st.caption(
        "Revenue risk is a model-based estimate, "
        "not a guaranteed future financial loss."
    )

    # Download Revenue Risk Report

    st.download_button(
        label="Download Revenue Risk Report",
        data=risk_summary.to_csv(index=False),
        file_name="revenue_risk_report.csv",
        mime="text/csv"
    )

# ================= RETENTION STRATEGIES =================

elif page == "Retention Strategies":

    st.title("🎯 Customer Retention Strategies")

    st.write(
        "Identify at-risk customers and recommend "
        "strategies to improve customer retention."
    )

    # Load Customer Retention Report

    retention_df = pd.read_csv(
        "customer_retention_report.csv"
    )

    # Customer Risk KPIs

    total_customers = len(retention_df)

    low_risk = (
        retention_df["Risk_Level"] == "Low Risk"
    ).sum()

    medium_risk = (
        retention_df["Risk_Level"] == "Medium Risk"
    ).sum()

    high_risk = (
        retention_df["Risk_Level"] == "High Risk"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Active Customers", total_customers)

    col2.metric("Low Risk", low_risk)

    col3.metric("Medium Risk", medium_risk)

    col4.metric("High Risk", high_risk)

    st.markdown("---")

    # Customer Risk Distribution

    st.subheader("Customer Risk Distribution")

    risk_counts = retention_df[
        "Risk_Level"
    ].value_counts().reset_index()

    risk_counts.columns = [
        "Risk Level",
        "Customers"
    ]

    fig = px.pie(
        risk_counts,
        names="Risk Level",
        values="Customers",
        hole=0.5,
        color="Risk Level",
        color_discrete_map={
            "Low Risk": "#83A99A",
            "Medium Risk": "#F59E0B",
            "High Risk": "#C98B8B"
        },
        title="Customer Risk Classification"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    # Recommended Retention Strategies

    st.subheader("Recommended Retention Strategies")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.success("🟢 Low-Risk Customers")

        st.markdown("""
        - Provide loyalty rewards.
        - Maintain regular engagement.
        - Offer customer benefits.
        - Monitor customer satisfaction.
        """)

    with col2:

        st.warning("🟠 Medium-Risk Customers")

        st.markdown("""
        - Provide personalized discounts.
        - Collect customer feedback.
        - Recommend suitable service plans.
        - Improve customer experience.
        """)

    with col3:

        st.error("🔴 High-Risk Customers")

        st.markdown("""
        - Provide priority customer support.
        - Offer special retention discounts.
        - Resolve service-related complaints.
        - Encourage long-term contracts.
        """)

    st.markdown("---")

    # Interactive Customer Filters

    st.subheader("Customer Retention Report")

    col1, col2, col3 = st.columns(3)

    with col1:

        selected_risk = st.selectbox(
            "Select Risk Level",
            [
                "All",
                "Low Risk",
                "Medium Risk",
                "High Risk"
            ]
        )

    with col2:

        selected_contract = st.selectbox(
            "Select Contract Type",
            [
                "All",
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

    with col3:

        customer_search = st.text_input(
            "Search Customer ID"
        )

    # Apply Filters

    filtered_retention = retention_df.copy()

    if selected_risk != "All":

        filtered_retention = filtered_retention[
            filtered_retention["Risk_Level"]
            == selected_risk
        ]

    if selected_contract != "All":

        filtered_retention = filtered_retention[
            filtered_retention["Contract"]
            == selected_contract
        ]

    if customer_search.strip():

        filtered_retention = filtered_retention[
            filtered_retention["customerID"]
            .astype(str)
            .str.contains(
                customer_search.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    # Sort Customers by Churn Probability

    filtered_retention = filtered_retention.sort_values(
        by="Churn_Probability",
        ascending=False
    )

    # Filtered Customer KPIs

    col1, col2 = st.columns(2)

    col1.metric(
        "Filtered Customers",
        len(filtered_retention)
    )

    col2.metric(
        "Estimated Revenue at Risk",
        f"{filtered_retention['Revenue_At_Risk'].sum():,.2f}"
    )

    # Display Customer Report

    display_df = filtered_retention.copy()

    display_df["Churn_Probability"] = (
        display_df["Churn_Probability"] * 100
    ).round(2)

    display_df = display_df.rename(
        columns={
            "Churn_Probability": "Churn Probability (%)"
        }
    )

    if display_df.empty:

        st.warning(
            "No customers match the selected filters."
        )

    else:

        st.dataframe(
            display_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        # Download Filtered Report

        st.download_button(
            label="Download Customer Retention Report",
            data=display_df.to_csv(index=False),
            file_name="filtered_retention_report.csv",
            mime="text/csv"
        )

    st.markdown("---")

    st.caption(
        "Risk levels are based on model predictions. "
        "Retention strategies are rule-based business "
        "recommendations, not guaranteed outcomes."
    )
# ================= ABOUT PROJECT =================

elif page == "About Project":

    st.title("📘 About Project")

    st.header(
        "Customer Churn Prediction and Business Analytics"
    )

    st.write("""
    This project is a Machine Learning and Data Analytics
    based application designed to predict customer churn,
    analyze customer behavior, estimate financial risks,
    and recommend customer retention strategies.
    """)

    st.markdown("---")

    # Problem Statement

    st.subheader("🎯 Problem Statement")

    st.write("""
    Customer churn is a major challenge for
    telecommunication companies. Losing customers can
    reduce revenue and increase customer acquisition costs.

    This project aims to identify customers who are likely
    to churn and provide meaningful business insights
    to support customer retention decisions.
    """)

    st.markdown("---")

    # Project Objectives

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyze customer behavior and churn patterns.
    - Identify major factors associated with customer churn.
    - Develop and evaluate Machine Learning models.
    - Predict customer churn using live user inputs.
    - Identify high-risk customers.
    - Estimate revenue loss and potential revenue risk.
    - Recommend customer retention strategies.
    - Develop an interactive business analytics website.
    """)

    st.markdown("---")

    # Dataset Information

    st.subheader("📂 Dataset Information")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", "7,043")

    col2.metric("Total Columns", "21")

    col3.metric("Input Features", "19")

    col4.metric("Target Variable", "Churn")

    st.write("**Dataset:** IBM Telco Customer Churn")

    st.write("**Problem Type:** Binary Classification")

    st.write("**Training Data:** 80%")

    st.write("**Testing Data:** 20%")

    st.markdown("---")

    # Project Methodology

    st.subheader("⚙ Project Methodology")

    st.markdown("""
    1. Data Collection
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Data Preprocessing
    5. Machine Learning Model Training
    6. Model Evaluation and Comparison
    7. Best Model Selection
    8. Business Analytics
    9. Customer Retention Strategies
    10. Streamlit Website Development
    """)

    st.markdown("---")

    # Technologies Used

    st.subheader("💻 Technologies Used")

    technology_data = pd.DataFrame({

        "Technology": [
            "Python",
            "Pandas",
            "Matplotlib",
            "Seaborn",
            "Scikit-learn",
            "Joblib",
            "Plotly",
            "Streamlit",
            "VS Code"
        ],

        "Purpose": [
            "Programming Language",
            "Data Manipulation and Analysis",
            "Data Visualization",
            "Statistical Visualization",
            "Machine Learning",
            "Model Saving and Loading",
            "Interactive Visualization",
            "Web Application Development",
            "Development Environment"
        ]
    })

    st.dataframe(
        technology_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # Machine Learning Models

    st.subheader("🤖 Machine Learning Models")

    st.markdown("""
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - Support Vector Machine (SVM)
    """)

    st.success(
        "Selected Model: Logistic Regression"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "80.55%")

    col2.metric("F1-Score", "60.40%")

    col3.metric("ROC-AUC", "84.19%")

    st.markdown("---")

    # Project Outcomes

    st.subheader("📊 Project Outcomes")

    st.markdown("""
    - Interactive Business Analytics Dashboard
    - Live Customer Churn Prediction
    - Customer Risk Classification
    - Customer Segmentation
    - Revenue Loss Analysis
    - Predictive Revenue Risk Analysis
    - Customer Retention Recommendations
    - Downloadable Business Reports
    """)

    st.markdown("---")

    # Project Limitations

    st.subheader("Project Limitations")

    st.markdown("""
    - The model is trained on a historical telecom dataset.
    - Predictions are estimates, not guaranteed outcomes.
    - Revenue loss and revenue risk are estimated values.
    - Retention strategies are rule-based recommendations.
    - The application is not connected to a live telecom database.
    - Independent external model validation has not been performed.
    """)

    st.markdown("---")

    # Future Scope

    st.subheader("🚀 Future Scope")

    st.markdown("""
    - Integration with real-time customer databases.
    - Automated model retraining.
    - Advanced customer retention recommendations.
    - Integration with Business Intelligence tools.
    - Cloud-based deployment and monitoring.
    """)

    st.markdown("---")

    # Developer Information

    st.subheader("👨‍💻 Developer Information")

    st.write("**Developed By:** Mehakpreet kaur")

    st.write("**Registartion Number:** 12300129")

    st.write("**Course:** Btech CS & AI")

    st.write("**University:**DAV UNIVERSITY")

    st.write("**Project Domain:** Data Analytics and Machine Learning")

    st.markdown("---")

    st.caption(
        "Customer Churn Prediction and Business Analytics "
        "| Developed using Python and Streamlit"
    )
