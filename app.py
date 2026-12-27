import os, joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "titanic_logreg_model.pkl"))

model = load_model()
st.title("🚢 Titanic Survival Predictor")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], format_func=lambda x: f"{x} Class")
    sex = st.selectbox("Sex", ["female", "male"])
    age = st.number_input("Age", 0.0, 100.0, 28.0, 1.0)
    embarked = st.selectbox("Embarked", ["S", "C", "Q"])
with col2:
    sibsp = st.number_input("Siblings / Spouses (sibsp)", 0, 10, 0, 1)
    parch = st.number_input("Parents / Children (parch)", 0, 10, 0, 1)
    fare = st.number_input("Fare (£)", 0.0, 600.0, 32.0, 1.0)

if st.button("Predict Survival", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp, "parch": parch, "fare": fare, "embarked": embarked}])
    pred, prob = model.predict(input_df)[0], float(model.predict_proba(input_df)[0][1])
    (st.success if pred == 1 else st.error)(f"### {'Survived (1)' if pred == 1 else 'Did Not Survive (0)'} — {prob:.1%} probability")
    st.progress(prob)