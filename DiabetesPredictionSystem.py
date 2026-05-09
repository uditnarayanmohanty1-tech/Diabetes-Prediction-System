import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# ── Generate Dataset ──────────────────────────────────────────
@st.cache_data
def generate_data():
    np.random.seed(42)
    n = 1000

    # Non-diabetic patients (label=0)
    non_diabetic = {
        'Pregnancies': np.random.randint(0, 4, n//2),
        'Glucose': np.random.normal(90, 15, n//2).clip(60, 130),
        'BloodPressure': np.random.normal(70, 8, n//2).clip(50, 90),
        'SkinThickness': np.random.normal(20, 5, n//2).clip(10, 35),
        'Insulin': np.random.normal(80, 20, n//2).clip(20, 150),
        'BMI': np.random.normal(26, 4, n//2).clip(18, 35),
        'DiabetesPedigreeFunction': np.random.normal(0.3, 0.1, n//2).clip(0.1, 0.6),
        'Age': np.random.randint(20, 45, n//2),
        'Outcome': np.zeros(n//2)
    }

    # Diabetic patients (label=1)
    diabetic = {
        'Pregnancies': np.random.randint(2, 12, n//2),
        'Glucose': np.random.normal(145, 20, n//2).clip(110, 200),
        'BloodPressure': np.random.normal(82, 10, n//2).clip(65, 110),
        'SkinThickness': np.random.normal(33, 7, n//2).clip(20, 55),
        'Insulin': np.random.normal(160, 50, n//2).clip(80, 300),
        'BMI': np.random.normal(35, 5, n//2).clip(25, 55),
        'DiabetesPedigreeFunction': np.random.normal(0.6, 0.2, n//2).clip(0.3, 1.5),
        'Age': np.random.randint(35, 70, n//2),
        'Outcome': np.ones(n//2)
    }

    df = pd.concat([
        pd.DataFrame(non_diabetic),
        pd.DataFrame(diabetic)
    ]).sample(frac=1, random_state=42).reset_index(drop=True)

    return df

# ── Train Model ───────────────────────────────────────────────
@st.cache_data
def train_model():
    df = generate_data()
    features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    X = df[features]
    y = df['Outcome']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    return model, scaler, acc, features

# ── App ───────────────────────────────────────────────────────
st.set_page_config(page_title="Diabetes Predictor", page_icon="🏥", layout="wide")
st.title("🏥 Diabetes Prediction System")
st.write("Enter patient health data to predict diabetes risk using AI!")
st.caption("Day 10 of 30-Day AI/ML Challenge by Udit Narayan Mohanty")
st.divider()

model, scaler, acc, features = train_model()

# Stats
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🎯 Model Accuracy", f"{round(acc*100, 2)}%")
with col2:
    st.metric("🤖 Algorithm", "Gradient Boosting")
with col3:
    st.metric("🏥 Use Case", "Medical Diagnosis")

st.divider()

# ── Input Form ────────────────────────────────────────────────
st.subheader("👤 Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("**Basic Info**")
    age = st.slider("🎂 Age", 20, 80, 35)
    pregnancies = st.slider("🤰 Pregnancies", 0, 15, 2)
    bmi = st.slider("⚖️ BMI", 15.0, 55.0, 28.0, 0.1)

with col2:
    st.write("**Blood Tests**")
    glucose = st.slider("🩸 Glucose Level (mg/dL)", 60, 200, 100)
    insulin = st.slider("💉 Insulin Level (μU/mL)", 20, 300, 80)
    blood_pressure = st.slider("❤️ Blood Pressure (mm Hg)", 40, 120, 72)

with col3:
    st.write("**Other Measurements**")
    skin_thickness = st.slider("📏 Skin Thickness (mm)", 10, 60, 22)
    dpf = st.slider("🧬 Diabetes Pedigree Function", 0.1, 2.5, 0.4, 0.01,
                    help="Family history score — higher means more family history of diabetes")

if st.button("🔍 Predict Diabetes Risk", use_container_width=True):
    input_data = np.array([[pregnancies, glucose, blood_pressure,
                            skin_thickness, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]
    risk_percent = round(probability[1] * 100, 1)

    st.divider()
    st.subheader("🔬 Prediction Result")

    col1, col2, col3 = st.columns(3)
    with col1:
        if prediction == 1:
            st.error(f"## 🚨 HIGH RISK\nDiabetes Detected")
        else:
            st.success(f"## ✅ LOW RISK\nNo Diabetes Detected")

    with col2:
        st.metric("⚠️ Diabetes Risk", f"{risk_percent}%")

    with col3:
        st.metric("✅ Healthy Probability", f"{round(probability[0]*100, 1)}%")

    # Risk Gauge
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_percent,
        title={'text': "Diabetes Risk %"},
        number={'suffix': "%"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#00F7FF"},
            'steps': [
                {'range': [0, 30], 'color': "#00CC88"},
                {'range': [30, 60], 'color': "#FFD700"},
                {'range': [60, 100], 'color': "#FF4B4B"},
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': risk_percent
            }
        }
    ))
    fig.update_layout(height=300, template='plotly_dark')
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Health Analysis ────────────────────────────────────────
    st.subheader("📊 Patient Health Analysis")

    # Normal ranges
    normal_ranges = {
        'Glucose': (70, 100),
        'BloodPressure': (60, 80),
        'BMI': (18.5, 24.9),
        'Insulin': (20, 100),
        'SkinThickness': (10, 30),
    }

    patient_values = {
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'BMI': bmi,
        'Insulin': insulin,
        'SkinThickness': skin_thickness,
    }

    health_data = []
    for metric, value in patient_values.items():
        low, high = normal_ranges[metric]
        if value < low:
            status = "⬇️ Low"
        elif value > high:
            status = "⬆️ High"
        else:
            status = "✅ Normal"
        health_data.append({
            'Metric': metric,
            'Your Value': value,
            'Normal Range': f"{low} - {high}",
            'Status': status
        })

    health_df = pd.DataFrame(health_data)
    st.dataframe(health_df, use_container_width=True)

    # Feature Importance
    st.divider()
    st.subheader("🔑 Key Risk Factors")
    importance_df = pd.DataFrame({
        'Factor': ['Glucose', 'BMI', 'Age', 'Insulin',
                  'BloodPressure', 'Pregnancies', 'SkinThickness', 'Family History'],
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)

    fig2 = px.bar(importance_df, x='Importance', y='Factor',
                  orientation='h', color='Importance',
                  color_continuous_scale='RdYlGn',
                  template='plotly_dark')
    fig2.update_layout(height=350, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

    # Tips
    st.divider()
    st.subheader("💡 Health Recommendations")
    if glucose > 100:
        st.warning("🩸 Your glucose is high — reduce sugar intake and exercise regularly")
    if bmi > 25:
        st.warning("⚖️ Your BMI is high — maintain healthy diet and exercise")
    if blood_pressure > 80:
        st.warning("❤️ Blood pressure is high — reduce salt intake and stress")
    if insulin > 100:
        st.warning("💉 Insulin level is high — consult a doctor immediately")
    if age > 45:
        st.info("🎂 Age is a risk factor — get regular diabetes checkups")
    if prediction == 0:
        st.success("✅ Keep maintaining your healthy lifestyle!")

st.divider()
st.caption("⚠️ This is for educational purposes only. Always consult a real doctor.")
st.caption("Built with Python + Streamlit + Gradient Boosting | Udit Narayan Mohanty")