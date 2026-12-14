
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Diabetes Risk Analytics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
}

[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #FFFFFF;
}

.subtitle {
    font-size: 16px;
    color: #CBD5E1;
}

h1, h2, h3, p, label {
    color: #F1F5F9;
}

div[data-testid="stMetric"] {
    background-color: #17243A;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {
    background-color: #17243A;
    color: #FFFFFF;
}

.stButton button, .stFormSubmitButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("models/xgboost_diabetes_model.pkl")


model = load_model()

with st.sidebar:
    st.title("🩺 Diabetes Analytics")
    st.write("Machine Learning Dashboard")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Risk Prediction", "About the Project"]
    )

    st.divider()
    st.caption("Dataset: CDC BRFSS 2015")
    st.caption("Model: XGBoost Classifier")


if page == "Risk Prediction":

    st.markdown(
        '<p class="main-title">Diabetes Risk Prediction</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Explore health indicators and generate machine learning predictions.</p>',
        unsafe_allow_html=True
    )

    st.info(
        "Educational project only. Predictions are not medical diagnoses."
    )

    st.header("Health Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            HighBP = st.selectbox("High Blood Pressure", [0, 1])
            HighChol = st.selectbox("High Cholesterol", [0, 1])
            CholCheck = st.selectbox("Cholesterol Check in Last 5 Years", [0, 1])
            BMI = st.number_input("BMI", 10, 100, 25)
            Smoker = st.selectbox("Smoked at Least 100 Cigarettes", [0, 1])
            Stroke = st.selectbox("History of Stroke", [0, 1])
            HeartDiseaseorAttack = st.selectbox("Heart Disease or Heart Attack", [0, 1])
            PhysActivity = st.selectbox("Physical Activity", [0, 1])
            Fruits = st.selectbox("Consume Fruit Daily", [0, 1])
            Veggies = st.selectbox("Consume Vegetables Daily", [0, 1])
            HvyAlcoholConsump = st.selectbox("Heavy Alcohol Consumption", [0, 1])

        with col2:
            AnyHealthcare = st.selectbox("Has Healthcare Coverage", [0, 1])
            NoDocbcCost = st.selectbox("Unable to See Doctor Due to Cost", [0, 1])
            GenHlth = st.selectbox("General Health (1=Excellent, 5=Poor)", [1, 2, 3, 4, 5])
            MentHlth = st.slider("Mental Health Not Good (Days)", 0, 30, 0)
            PhysHlth = st.slider("Physical Health Not Good (Days)", 0, 30, 0)
            DiffWalk = st.selectbox("Difficulty Walking", [0, 1])
            Sex = st.selectbox("Sex (0=Female, 1=Male)", [0, 1])
            Age = st.slider("Age Category (1-13)", 1, 13, 8)
            Education = st.slider("Education Level (1-6)", 1, 6, 4)
            Income = st.slider("Income Level (1-8)", 1, 8, 5)

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "HighBP": HighBP,
            "HighChol": HighChol,
            "CholCheck": CholCheck,
            "BMI": BMI,
            "Smoker": Smoker,
            "Stroke": Stroke,
            "HeartDiseaseorAttack": HeartDiseaseorAttack,
            "PhysActivity": PhysActivity,
            "Fruits": Fruits,
            "Veggies": Veggies,
            "HvyAlcoholConsump": HvyAlcoholConsump,
            "AnyHealthcare": AnyHealthcare,
            "NoDocbcCost": NoDocbcCost,
            "GenHlth": GenHlth,
            "MentHlth": MentHlth,
            "PhysHlth": PhysHlth,
            "DiffWalk": DiffWalk,
            "Sex": Sex,
            "Age": Age,
            "Education": Education,
            "Income": Income
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.divider()
        st.header("Prediction Results")

        metric1, metric2 = st.columns(2)

        with metric1:
            st.metric(
                "Estimated Model Probability",
                f"{probability:.1%}"
            )

        with metric2:
            st.metric(
                "Model Classification",
                "Positive" if prediction == 1 else "Negative"
            )

        st.progress(float(probability))

        if prediction == 1:
            st.warning(
                "The model classified this input as diabetes-positive."
            )
        else:
            st.success(
                "The model classified this input as diabetes-negative."
            )

        st.caption(
            "This probability is a model output, not a clinically "
            "validated personal risk estimate."
        )


elif page == "About the Project":

    st.markdown(
        '<p class="main-title">About the Project</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">An exploration of machine learning and explainable healthcare analytics.</p>',
        unsafe_allow_html=True
    )

    st.write("""
    This project uses machine learning to explore relationships between
    health indicators and self-reported diabetes status.

    **Dataset:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015.

    **Machine Learning Models:**
    - Logistic Regression
    - Balanced Logistic Regression
    - Random Forest
    - XGBoost

    **Technologies:**
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - XGBoost
    - SHAP
    - Streamlit
    """)

    st.divider()

    st.header("XGBoost Model Performance")

    st.write(
        "Performance on the held-out test dataset at the default "
        "0.50 classification threshold."
    )

    row1_col1, row1_col2, row1_col3 = st.columns(3)

    with row1_col1:
        st.metric("Accuracy", "70.53%")

    with row1_col2:
        st.metric("Diabetes Precision", "31.57%")

    with row1_col3:
        st.metric("Diabetes Recall", "79.38%")

    row2_col1, row2_col2, row2_col3 = st.columns(3)

    with row2_col1:
        st.metric("Diabetes F1-Score", "45.17%")

    with row2_col2:
        st.metric("ROC-AUC", "81.89%")

    with row2_col3:
        st.metric("PR-AUC", "44.57%")

    st.info(
        "The model identifies approximately 79% of positive cases "
        "at this threshold, but its relatively low precision means "
        "it also produces false positives."
    )

    st.divider()

    st.header("Model Comparison")

    st.write(
        "Compare the performance of four machine learning models."
    )

    st.subheader("F1-Score Comparison")
    st.image(
        "visuals/model_f1_comparison.png",
        use_container_width=True
    )

    st.subheader("ROC Curve Comparison")
    st.image(
        "visuals/roc_curve_comparison.png",
        use_container_width=True
    )

    st.subheader("Precision-Recall Comparison")
    st.image(
        "visuals/precision_recall_comparison.png",
        use_container_width=True
    )

    st.divider()

    st.header("Feature Importance")

    st.write(
        "These visualizations show which health indicators contributed "
        "most to the Random Forest model's predictions."
    )

    st.subheader("Random Forest Feature Importance")
    st.image(
        "visuals/random_forest_feature_importance.png",
        use_container_width=True
    )

    st.divider()

    st.header("Explainable AI: SHAP Analysis")

    st.write(
        "SHAP helps explain how individual features influence model "
        "predictions. These plots were generated using a sample of "
        "200 test observations."
    )

    st.subheader("SHAP Feature Importance")
    st.image(
        "visuals/shap_feature_importance.png",
        use_container_width=True
    )

    st.subheader("SHAP Summary Plot")
    st.image(
        "visuals/shap_summary_plot.png",
        use_container_width=True
    )

    st.caption(
        "Feature importance and SHAP values describe model behavior "
        "and predictive associations, not causation."
    )

    st.divider()

    st.header("Project Goals")

    st.write("""
    - Explore health indicators.
    - Compare machine learning models.
    - Evaluate model performance.
    - Explain predictions using feature importance and SHAP.
    """)

    st.markdown(
        "[View Project on GitHub](https://github.com/amanrunwal/diabetes-risk-prediction)"
    )


st.divider()

st.caption(
    "Diabetes Risk Prediction & Explainable Healthcare Analytics | Educational Use Only"
)
