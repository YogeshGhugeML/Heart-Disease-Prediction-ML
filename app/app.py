import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from datetime import datetime

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="HeartCare | Heart Health Assessment",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# PROFESSIONAL UI STYLING
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #F4F7FB;
    font-family: 'Inter', sans-serif;
    color: #18324B;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Hide default Streamlit elements */
#MainMenu, footer {
    visibility: hidden;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #123B64, #087E8B);
    padding: 38px;
    border-radius: 20px;
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(18,59,100,0.12);
}

.hero-title {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin: 0 0 10px 0;
}

.hero-subtitle {
    color: #E5F4F8;
    font-size: 15px;
    margin: 0;
}

/* Main heading */
.main-heading {
    color: #123B64;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 5px;
}

.main-description {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Section headings */
.section-title {
    color: #123B64;
    font-size: 22px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #64748B;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Labels */
.stSelectbox label,
.stNumberInput label,
.stSlider label {
    color: #263F59 !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}

/* Input fields */
.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {
    background: white !important;
    color: #18324B !important;
    border-radius: 9px !important;
    border: 1px solid #DCE5EF !important;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid #E3EAF2;
    border-radius: 15px;
}

/* Buttons */
.stFormSubmitButton button,
.stDownloadButton button {
    background: linear-gradient(90deg, #087E8B, #096B83);
    color: white !important;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
    font-size: 15px;
}

.stFormSubmitButton button:hover,
.stDownloadButton button:hover {
    background: #075B70;
    color: white !important;
}

/* Results */
.positive-result {
    background: #FFF1F0;
    border-left: 6px solid #D64545;
    border-radius: 12px;
    padding: 22px;
    color: #842029;
}

.negative-result {
    background: #EAF8F0;
    border-left: 6px solid #198754;
    border-radius: 12px;
    padding: 22px;
    color: #146C43;
}

/* Metric cards */
.metric-card {
    background: white;
    border: 1px solid #E3EAF2;
    border-radius: 14px;
    padding: 22px;
    text-align: center;
}

.metric-value {
    color: #087E8B;
    font-size: 27px;
    font-weight: 800;
}

.metric-label {
    color: #64748B;
    font-size: 13px;
    margin-top: 5px;
}

/* Footer */
.footer {
    text-align: center;
    padding: 25px;
    color: #64748B;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL FILES
# =====================================================

@st.cache_resource
def load_files():
    model = joblib.load("models/KNN_heart_d.pkl")
    scaler = joblib.load("models/scaler.pkl")
    columns = joblib.load("models/columns.pkl")
    return model, scaler, columns


try:
    model, scaler, expected_columns = load_files()

except Exception as e:
    st.error("Unable to load model files.")
    st.write(
        "Check KNN_heart_d.pkl, scaler.pkl and columns.pkl "
        "in your frontend folder."
    )
    st.exception(e)
    st.stop()


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">❤️ HeartCare</div>
    <div class="hero-subtitle">
        Smart Heart Health Assessment ·
        An interactive machine learning application
    </div>
</div>
""", unsafe_allow_html=True)


st.markdown(
    '<div class="main-heading">Heart Health Assessment</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-description">'
    'Enter patient details and clinical measurements to generate an assessment.'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# INPUT FORM
# =====================================================

with st.form("heart_assessment_form"):

    # PERSONAL INFORMATION

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Basic patient details</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider(
            "Age (years)",
            18, 100, 40
        )

    with col2:
        sex = st.selectbox(
            "Sex",
            ["M", "F"],
            format_func=lambda x: "Male" if x == "M" else "Female"
        )

    st.divider()

    # HEART PARAMETERS

    st.markdown(
        '<div class="section-title">🫀 Heart Health Parameters</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Clinical measurements and health indicators'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=250,
            value=120
        )

    with col2:
        cholesterol = st.number_input(
            "Cholesterol (mg/dl)",
            min_value=100,
            max_value=700,
            value=200
        )

    with col3:
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar",
            [0, 1],
            format_func=lambda x:
                "Normal (≤ 120 mg/dl)" if x == 0
                else "High (> 120 mg/dl)"
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

    with col2:
        max_hr = st.number_input(
            "Maximum Heart Rate",
            min_value=60,
            max_value=250,
            value=150
        )

    with col3:
        oldpeak = st.number_input(
            "Oldpeak",
            min_value=-3.0,
            max_value=10.0,
            value=0.0,
            step=0.1
        )

    st.divider()

    # SYMPTOMS

    st.markdown(
        '<div class="section-title">⚕️ Symptoms & Exercise Information</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Symptoms and exercise-related observations'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"],
            format_func=lambda x: {
                "ATA": "Atypical Angina",
                "NAP": "Non-Anginal Pain",
                "TA": "Typical Angina",
                "ASY": "Asymptomatic"
            }[x]
        )

    with col2:
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["N", "Y"],
            format_func=lambda x: "No" if x == "N" else "Yes"
        )

    col1, col2 = st.columns(2)

    with col1:
        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    with col2:
        st.info(
            "Use accurate measurements from available medical records."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    submitted = st.form_submit_button(
        "🔍 Analyse Heart Health",
        use_container_width=True
    )


# =====================================================
# PREDICTION + REPORT
# =====================================================

if submitted:

    try:

        # Create patient input

        input_data = pd.DataFrame([{
            "Age": age,
            "Sex": sex,
            "ChestPainType": chest_pain,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "RestingECG": resting_ecg,
            "MaxHR": max_hr,
            "ExerciseAngina": exercise_angina,
            "Oldpeak": oldpeak,
            "ST_Slope": st_slope
        }])

        # One-hot encoding

        encoded_data = pd.get_dummies(input_data)

        # Match training columns

        encoded_data = encoded_data.reindex(
            columns=expected_columns,
            fill_value=0
        )

        # Scaling

        scaled_data = scaler.transform(encoded_data)

        # Prediction

        prediction = model.predict(scaled_data)[0]

        probability = None

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(scaled_data)[0]
            classes = list(model.classes_)

            if 1 in classes:
                probability = (
                    probabilities[classes.index(1)] * 100
                )

        prediction_text = (
            "Positive" if prediction == 1 else "Negative"
        )

        # RESULTS

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">📊 Assessment Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-subtitle">'
            'Prediction generated from the submitted information'
            '</div>',
            unsafe_allow_html=True
        )

        if prediction == 1:

            st.markdown("""
            <div class="positive-result">
                <h2>⚠️ Positive Prediction</h2>
                <p>
                    The model has returned a positive prediction
                    for a heart disease indicator. This is not a
                    medical diagnosis. Please consult a qualified
                    healthcare professional for further evaluation.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="negative-result">
                <h2>✅ Negative Prediction</h2>
                <p>
                    The model has returned a negative prediction.
                    This does not guarantee that the patient is free
                    from heart disease. Seek medical advice if symptoms
                    or concerns are present.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # METRICS

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{prediction_text}</div>
                <div class="metric-label">Model Prediction</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:

            probability_text = (
                f"{probability:.2f}%"
                if probability is not None
                else "Not available"
            )

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{probability_text}</div>
                <div class="metric-label">
                    Model Positive-Class Probability
                </div>
            </div>
            """, unsafe_allow_html=True)

        # GAUGE

        if probability is not None:

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown(
                '<div class="section-title">📈 Prediction Probability</div>',
                unsafe_allow_html=True
            )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability,
                    number={
                        "suffix": "%",
                        "font": {
                            "size": 38,
                            "color": "#123B64"
                        }
                    },
                    title={
                        "text": "Model Positive-Class Probability",
                        "font": {
                            "size": 16,
                            "color": "#52657A"
                        }
                    },
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#087E8B"},
                        "bgcolor": "white",
                        "borderwidth": 1,
                        "bordercolor": "#D5DFEA"
                    }
                )
            )

            fig.update_layout(
                height=300,
                margin=dict(l=30, r=30, t=70, b=20),
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "This is the model's estimated positive-class probability, "
                "not a clinically validated measure of disease risk."
            )

        # PATIENT SUMMARY

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">📄 Patient Summary</div>',
            unsafe_allow_html=True
        )

        # Build report from original inputs.
        # Age is already included; do not insert it again.

        report = input_data.copy()

        report["Prediction"] = prediction_text

        report["Model_Positive_Probability"] = (
            round(probability, 2)
            if probability is not None
            else "Not available"
        )

        report["Assessment_Date"] = datetime.now().strftime(
            "%d-%m-%Y %H:%M"
        )

        st.dataframe(
            report,
            use_container_width=True,
            hide_index=True
        )

        # DOWNLOAD

        csv = report.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Assessment Report",
            data=csv,
            file_name="heart_health_assessment.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as e:

        st.error("Prediction could not be completed.")
        st.exception(e)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<hr>

<div class="footer">
    <h3 style="color:#123B64;">❤️ HeartCare</h3>
    <p>Heart Health Assessment</p>
    <p>
        Educational project only. Not a substitute for professional
        medical advice, diagnosis or treatment.
    </p>
</div>
""", unsafe_allow_html=True)
