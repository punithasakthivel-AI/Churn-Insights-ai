import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

# =====================================
# PAGE SETTINGS
# =====================================

st.set_page_config(
    page_title="Churn Insights AI",
    page_icon="🌌",
    layout="wide"
)

# =====================================
# PREMIUM DARK THEME
# =====================================

st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #34345e;
}

h1, h2, h3 {
    color: #e5e7ff !important;
}

p, label {
    color: #cbd5e1;
}

.hero {
    background: linear-gradient(120deg,#171d3d,#38205f);
    padding: 55px 30px;
    border-radius: 22px;
    border: 1px solid #6552a8;
    text-align: center;
}

.hero h1 {
    font-size: 42px;
    color: white !important;
}

.hero p {
    color: #d5ccff;
    font-size: 17px;
}

.metric-box {
    background: linear-gradient(135deg,#1b2540,#30204d);
    border: 1px solid #51458b;
    border-radius: 15px;
    padding: 20px;
    text-align: center;
}

.metric-box h2 {
    color: #a78bfa !important;
    font-size: 30px;
}

.metric-box p {
    color: #cbd5e1;
}

div[data-testid="stMetric"] {
    background: #1b2540;
    border: 1px solid #51458b;
    padding: 15px;
    border-radius: 12px;
}

.stButton button {
    background: #7048d8;
    color: white;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# LOAD DATASET
# =====================================

@st.cache_data
def load_data():
    return pd.read_csv("subscription-churn-sample.csv")


try:
    df = load_data()
except Exception as error:
    st.error("Dataset could not be loaded.")
    st.write(error)
    st.stop()

df.columns = df.columns.astype(str).str.strip()


# =====================================
# SIDEBAR
# =====================================

st.sidebar.markdown("# 🌌 CHURN INSIGHTS AI")
st.sidebar.caption("Customer Analytics Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Dashboard",
        "Data Exploration",
        "Churn Analysis",
        "Baseline Model",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("AI & ML Internship Project")


# =====================================
# HOME PAGE
# =====================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>🌌 Welcome to Churn Insights AI</h1>
        <p>Transforming Customer Data into Intelligent Insights</p>
        <p>
        Discover customer behaviour.
        Explore churn patterns.
        Understand machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    st.markdown("## Explore Your Analytics Platform")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-box">
            <h2>📊</h2>
            <h3>Data Analytics</h3>
            <p>Explore customer data and discover patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-box">
            <h2>📉</h2>
            <h3>Churn Insights</h3>
            <p>Understand customer churn distribution.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-box">
            <h2>🤖</h2>
            <h3>Machine Learning</h3>
            <p>Explore a Logistic Regression baseline model.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.markdown("### 🚀 Explore the Project")

    st.link_button(
        "🔗 View GitHub Repository",
        "https://github.com/punithasakthivel-AI/Churn-Insights-ai", type="primary"
    )

    st.link_button("💼 Connect on LinkedIn", "https://www.linkedin.com/in/punithasri-sakthivel-025186384", type="primary")
  
    st.caption("Built with Python, Streamlit and Machine Learning.")


# =====================================
# DASHBOARD
# =====================================

elif page == "Dashboard":

    st.title("📊 Business Dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Customers", f"{len(df):,}")
    c2.metric("Total Features", f"{df.shape[1]:,}")
    c3.metric("Missing Values", f"{df.isna().sum().sum():,}")

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isna().sum().values
    })

    st.dataframe(info, use_container_width=True)


# =====================================
# DATA EXPLORATION
# =====================================

elif page == "Data Exploration":

    st.title("🔍 Data Exploration")

    st.write("Dataset Shape:", df.shape)

    st.subheader("Statistical Summary")
    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Feature Distribution")

    column = st.selectbox("Select a Feature", df.columns)

    if pd.api.types.is_numeric_dtype(df[column]):

        fig = px.histogram(
            df,
            x=column,
            title=f"Distribution of {column}",
            template="plotly_dark"
        )

    else:

        counts = df[column].astype(str).value_counts().head(15)

        fig = px.bar(
            x=counts.index,
            y=counts.values,
            labels={"x": column, "y": "Count"},
            title=f"Distribution of {column}",
            template="plotly_dark"
        )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Missing Value Analysis")

    missing = df.isna().sum().reset_index()
    missing.columns = ["Feature", "Missing Values"]

    fig = px.bar(
        missing,
        x="Feature",
        y="Missing Values",
        template="plotly_dark",
        title="Missing Values by Feature"
    )

    st.plotly_chart(fig, use_container_width=True)


# =====================================
# CHURN ANALYSIS
# =====================================

elif page == "Churn Analysis":

    st.title("📉 Customer Churn Analysis")

    candidates = [
        col for col in df.columns
        if col.lower().replace(" ", "_") in [
            "churn", "exited", "attrition",
            "is_churn", "customer_churn", "churned"
        ]
    ]

    if not candidates:
        st.info("Choose the target column in the Baseline Model page.")
    else:

        target = st.selectbox("Select Churn Column", candidates)

        counts = df[target].fillna("Missing").astype(str).value_counts()

        c1, c2 = st.columns(2)

        with c1:
            fig = px.pie(
                values=counts.values,
                names=counts.index,
                hole=0.55,
                title="Customer Churn Distribution",
                template="plotly_dark"
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.bar(
                x=counts.index,
                y=counts.values,
                title="Customer Churn Count",
                template="plotly_dark"
            )
            st.plotly_chart(fig, use_container_width=True)


# =====================================
# BASELINE MACHINE LEARNING
# =====================================

elif page == "Baseline Model":

    st.title("🤖 Logistic Regression Baseline Model")

    target = st.selectbox("Select Target Column", df.columns)

    st.caption("Choose the column that represents customer churn.")

    if st.button("Train Baseline Model"):

        data = df.dropna(subset=[target]).copy()

        if data[target].nunique() < 2:
            st.error("Target must contain at least two classes.")

        else:

            X = data.drop(columns=[target])
            y = data[target].astype(str)

            constant_columns = [
                col for col in X.columns
                if X[col].nunique(dropna=False) <= 1
            ]

            X = X.drop(columns=constant_columns)

            if X.shape[1] == 0:
                st.error("No usable feature columns found.")

            else:

                numeric_columns = X.select_dtypes(
                    include=["number"]
                ).columns.tolist()

                categorical_columns = X.select_dtypes(
                    exclude=["number"]
                ).columns.tolist()

                transformers = []

                if numeric_columns:
                    numeric_pipeline = Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ])

                    transformers.append(
                        ("numeric", numeric_pipeline, numeric_columns)
                    )

                if categorical_columns:
                    categorical_pipeline = Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ])

                    transformers.append(
                        ("categorical", categorical_pipeline, categorical_columns)
                    )

                preprocessor = ColumnTransformer(
                    transformers=transformers
                )

                model = Pipeline([
                    ("preprocessing", preprocessor),
                    ("classifier", LogisticRegression(max_iter=1000))
                ])

                try:

                    stratify_value = (
                        y if y.value_counts().min() >= 2 else None
                    )

                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.20,
                        random_state=42,
                        stratify=stratify_value
                    )

                    model.fit(X_train, y_train)

                    predictions = model.predict(X_test)

                    accuracy = accuracy_score(y_test, predictions)
                    precision = precision_score(
                        y_test, predictions,
                        average="weighted", zero_division=0
                    )
                    recall = recall_score(
                        y_test, predictions,
                        average="weighted", zero_division=0
                    )
                    f1 = f1_score(
                        y_test, predictions,
                        average="weighted", zero_division=0
                    )

                    st.success("Model training completed!")

                    st.subheader("Model Performance")

                    a, b, c, d = st.columns(4)

                    a.metric("Accuracy", f"{accuracy:.2%}")
                    b.metric("Precision", f"{precision:.2%}")
                    c.metric("Recall", f"{recall:.2%}")
                    d.metric("F1 Score", f"{f1:.2%}")

                    st.subheader("Confusion Matrix")

                    cm = confusion_matrix(
                        y_test,
                        predictions,
                        labels=model.classes_
                    )

                    fig = px.imshow(
                        cm,
                        x=model.classes_,
                        y=model.classes_,
                        text_auto=True,
                        color_continuous_scale="Purples",
                        template="plotly_dark",
                        title="Model Confusion Matrix"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    st.caption(
                        f"Training Records: {len(X_train)} | "
                        f"Testing Records: {len(X_test)}"
                    )

                except Exception as error:
                    st.error(f"Model training error: {error}")


# =====================================
# ABOUT PROJECT
# =====================================

elif page == "About Project":

    st.title("💡 About Churn Insights AI")

    st.markdown("""
    ### Project Objective

    To explore customer subscription data and understand
    customer churn using data analytics and machine learning.

    ### Project Modules

    - Data Loading
    - Data Cleaning
    - Data Exploration
    - Churn Analysis
    - Data Preprocessing
    - Logistic Regression
    - Model Evaluation

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Plotly
    - Streamlit
    - Scikit-learn
    - Jupyter Notebook

    ### Evaluation Metrics

    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - Confusion Matrix

    ### Internship

    **EdVyro AI/ML Internship**

    Project: Churn Data Exploration and Baseline Model
    """)

    st.link_button(
        "🔗 Visit GitHub Project",
        "https://github.com/punithasakthivel-AI/Churn-Insights-ai"
    )


# =====================================
# FOOTER
# =====================================

st.sidebar.divider()
st.sidebar.caption("🌌 Churn Insights AI")
st.sidebar.caption("Customer Analytics & Machine Learning")