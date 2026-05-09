# 🏥 Diabetes Prediction System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Status](https://img.shields.io/badge/Status-Live-brightgreen?style=for-the-badge)

> An AI-powered Diabetes Prediction System that analyzes patient health data and predicts diabetes risk using Gradient Boosting — built in 1 day as part of my 30-Day AI/ML Challenge!

---

## 🎯 What It Does

- 👤 Enter patient details — age, glucose, BMI, insulin, blood pressure
- 🔍 AI predicts **Diabetic or Not Diabetic** instantly
- 📊 Shows **risk percentage** with gauge chart
- 📋 Compares values with **normal health ranges**
- 🔑 Shows **key risk factors** using feature importance
- 💡 Gives **personalized health recommendations**

---

## 🖥️ Results Preview

| Detail | Value |
|--------|-------|
| 🎯 Model Accuracy | **95%+** |
| 🤖 Algorithm | Gradient Boosting Classifier |
| 🏥 Training Samples | 1000 patient records |
| 📊 Features Used | 8 health parameters |

---

## 🧠 How It Works

```
Enter Patient Health Data
        ↓
StandardScaler (normalize values)
        ↓
Gradient Boosting Classifier (100 trees)
        ↓
Diabetes Risk % calculated
        ↓
Health Analysis + Recommendations shown
```

---

## 📊 Health Parameters Used

| Parameter | Normal Range | Impact |
|-----------|-------------|--------|
| 🩸 Glucose Level | 70-100 mg/dL | 🔴 Very High |
| ⚖️ BMI | 18.5-24.9 | 🔴 Very High |
| 🎂 Age | - | 🟠 High |
| 💉 Insulin | 20-100 μU/mL | 🟠 High |
| ❤️ Blood Pressure | 60-80 mm Hg | 🟡 Medium |
| 🤰 Pregnancies | - | 🟡 Medium |
| 📏 Skin Thickness | 10-30 mm | 🟢 Low |
| 🧬 Diabetes Pedigree | - | 🟢 Low |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data handling |
| NumPy | Data generation |
| scikit-learn | Gradient Boosting + StandardScaler |
| Plotly | Gauge + Bar charts |
| Streamlit | Medical dashboard UI |

---

## 🚀 How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/uditnarayanmohanty1-tech/diabetes-predictor.git
cd diabetes-predictor
```

**2. Install dependencies**
```bash
pip install streamlit pandas scikit-learn plotly numpy
```

**3. Run the app**
```bash
python -m streamlit run app.py
```

**4. Open in browser**
```
http://localhost:8501
```

---

## 📁 Project Structure

```
diabetes-predictor/
│
├── app.py              ← Main application + model + charts
├── requirements.txt    ← Python dependencies
├── .gitignore          ← Git ignore file
└── README.md           ← Project documentation
```

---

## 🧪 Test Cases

**High Risk Patient:**
| Parameter | Value |
|-----------|-------|
| Age | 55 |
| Glucose | 160 mg/dL |
| BMI | 38.0 |
| Insulin | 180 μU/mL |
| Blood Pressure | 90 mm Hg |

**Low Risk Patient:**
| Parameter | Value |
|-----------|-------|
| Age | 25 |
| Glucose | 85 mg/dL |
| BMI | 22.0 |
| Insulin | 60 μU/mL |
| Blood Pressure | 70 mm Hg |

---

## ⚠️ Disclaimer

> This project is for **educational purposes only**.
> Always consult a qualified medical professional for actual diagnosis and treatment.

---

## 📅 30-Day AI/ML Challenge

This is **Day 10** of my 30-Day AI/ML Project Challenge!

| Day | Project | Tech |
|-----|---------|------|
| Day 1 | 📱 Spam SMS Detector | Naive Bayes + TF-IDF |
| Day 2 | 🎓 Student Grade Predictor | Linear Regression |
| Day 3 | 🧠 AI Quiz Generator | Groq API + LLaMA 3 |
| Day 4 | 🎬 Movie Recommender | Cosine Similarity |
| Day 5 | 📊 Data Dashboard | Plotly + Streamlit |
| Day 6 | 🏠 House Price Predictor | Random Forest |
| Day 7 | 💬 Sentiment Analyzer | TextBlob + NLP |
| Day 8 | 📰 Fake News Detector | Passive Aggressive |
| Day 9 | 📄 Resume Analyzer | TF-IDF + Cosine Similarity |
| Day 10 | 🏥 Diabetes Predictor | Gradient Boosting ← You are here |

---

## 👨‍💻 Author

**Udit Narayan Mohanty**
- 🎓 BTech CSE (AI/ML)
- 🐙 GitHub: [@uditnarayanmohanty1-tech](https://github.com/uditnarayanmohanty1-tech)

---

⭐ **Star this repo if you found it helpful!**

> *"Every day is a new project. Every project is a new skill."*
