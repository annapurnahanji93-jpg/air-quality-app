import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------- Page Settings -------------------
st.set_page_config(
    page_title="Air Quality Predictor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------- Title -------------------
st.title("🌿 Air Quality Prediction Web App")
st.markdown("""
Predict the **Air Quality Index (AQI)** based on environmental parameters.  
Also shows if air quality is **Low, Moderate, or High pollution**.
""")

# ------------------- Load Model -------------------
model = joblib.load("air_quality_model.pkl")

# ------------------- Sidebar Input -------------------
st.sidebar.header("Input Parameters")
pm25 = st.sidebar.slider("PM2.5", 0, 500, 100)
pm10 = st.sidebar.slider("PM10", 0, 500, 150)
no2 = st.sidebar.slider("NO2", 0, 200, 40)
co = st.sidebar.slider("CO", 0.0, 10.0, 1.2)
temp = st.sidebar.slider("Temperature (°C)", -10, 50, 30)

# ------------------- Predict AQI -------------------
if st.button("Predict AQI"):
    prediction = model.predict([[pm25, pm10, no2, co, temp]])[0]

    # AQI Category for Low/Moderate/High
    if prediction <= 100:
        simple_category = "Low Pollution ✅"
        color = "#4CAF50"
    elif prediction <= 200:
        simple_category = "Moderate Pollution ⚠️"
        color = "#FFEB3B"
    else:
        simple_category = "High Pollution 🔴"
        color = "#F44336"

    st.markdown(
        f"<h2 style='color:{color}'>Predicted AQI: {prediction:.2f} → {simple_category}</h2>", 
        unsafe_allow_html=True
    )

# ------------------- Show AQI Trends -------------------
st.subheader("AQI Trends by City")

# Load dataset
df = pd.read_csv("air_quality.csv")

plt.figure(figsize=(12,5))
sns.lineplot(data=df, x='Date', y='AQI', hue='City', marker='o')
plt.xticks(rotation=45)
plt.title("AQI Trends by City")
plt.tight_layout()

st.pyplot(plt)