import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE

# ---------------- CACHE MODEL ----------------
@st.cache_resource
def load_model():
    df = pd.read_csv("processed_burnout_dataset.csv")

    X = df.drop("Burnout_Risk", axis=1)
    y = df["Burnout_Risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    smote = SMOTE()
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    model = SVC(kernel="rbf", class_weight="balanced", probability=True)
    model.fit(X_train_res, y_train_res)

    return model, X.columns, X_test, y_test, X_train_res, y_train_res


model, columns, X_test, y_test, X_train_res, y_train_res = load_model()

# ---------------- UI ----------------
st.title("🧠 Burnout Risk Predictor")

st.subheader("Enter Details")

# ---------- STRING INPUTS (SELECTBOX) ----------
gender = st.selectbox("Gender", ["Male", "Female"])
status = st.selectbox("Status", ["Student", "Working", "Both"])

# ---------- NUMERIC INPUTS ----------
age = st.number_input("Age", min_value=10, max_value=40, step=1)

social_hours = st.number_input("Social Media Hours", min_value=0.0, max_value=12.0, step=0.5)
screen_time = st.number_input("Screen Time", min_value=0.0, max_value=12.0, step=0.5)

exercise = st.number_input("Exercise per Week", min_value=0.0, max_value=7.0, step=0.5)
study_hours = st.number_input("Study / Work Hours", min_value=0.0, max_value=12.0, step=0.5)

sleep = st.number_input("Sleep Quality Score", min_value=0.0, max_value=10.0, step=0.5)
anxiety = st.number_input("Anxiety Score", min_value=0.0, max_value=10.0, step=0.5)
overthinking = st.number_input("Overthinking Score", min_value=0.0, max_value=10.0, step=0.5)

# ---------------- ENCODING ----------------
gender_val = 1 if gender == "Female" else 0

status_student = 1 if status == "Student" else 0
status_working = 1 if status == "Working" else 0
status_both = 1 if status == "Both" else 0

input_dict = {
    "Age": age,
    "Gender_Female": gender_val,
    "Student_Working_Status_Student": status_student,
    "Student_Working_Status_Working": status_working,
    "Student_Working_Status_Both": status_both,
    "Daily_Social_Media_Hours": social_hours,
    "Screen_Time_Hours": screen_time,
    "Exercise_Frequency_per_Week": exercise,
    "Study_Work_Hours_per_Day": study_hours,
    "Sleep_Quality_Score": sleep,
    "Anxiety_Score": anxiety,
    "Overthinking_Score": overthinking,
}

input_df = pd.DataFrame([input_dict])
input_df = input_df.reindex(columns=columns, fill_value=0)

# ---------------- PREDICTION ----------------
if st.button("Predict Burnout Risk"):
    pred = model.predict(input_df)[0]
    probs = model.predict_proba(input_df)[0]

    mapping = {0: "Low", 1: "Medium", 2: "High"}
    result = mapping[pred]

    st.success(f"Burnout Risk: {result}")
# ---------------- PERFORMANCE ----------------
st.divider()
st.subheader("Model Performance")
st.write("Training Accuracy:", round(model.score(X_train_res, y_train_res), 3))
st.write("Testing Accuracy:", round(model.score(X_test, y_test), 3))