import streamlit as st
import pickle
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="AutoValue - Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)

# Custom CSS for Glassmorphism & High-End Look
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #1f4037, #99f2c8);
        background-attachment: fixed;
    }
    .stApp {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #fff;
    }
    div.stButton > button {
        background-color: #008080;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        transition: all 0.3s ease;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #00a0a0;
        transform: scale(1.05);
        box-shadow: 0 4px 15px rgba(0, 160, 160, 0.4);
    }
    .stNumberInput, .stSelectbox, .stSlider {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 5px;
    }
    .prediction-container {
        background: rgba(255, 255, 255, 0.2);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
        -webkit-backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    h1, h2, h3 {
        color: #ffffff !important;
        font-family: 'Inter', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

# Load model
try:
    model = pickle.load(open("model.pkl", "rb"))
except FileNotFoundError:
    st.error("Model file not found. Please ensure 'model.pkl' exists.")
    st.stop()

# Header Section
st.markdown("<h1 style='text-align: center;'>🚗 AutoValue: Car Price Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.2rem; opacity: 0.8;'>Precise estimates for your car based on market data</p>", unsafe_allow_html=True)

# Main Container
with st.container():
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Vehicle Details")
        present_price = st.number_input("💵 Present Showroom Price (in Lakhs)", min_value=0.1, max_value=100.0, value=5.0)
        kms_driven = st.number_input("🛣️ Total Kilometers Driven", min_value=0, max_value=500000, value=20000)
        car_age = st.slider("📅 Car Age (in Years)", 1, 30, 5)

    with col2:
        st.subheader("Specifications")
        owner = st.selectbox("👤 Number of Previous Owners", [0, 1, 2, 3])
        fuel = st.selectbox("⛽ Fuel Type", ["Petrol", "Diesel", "CNG"])
        seller = st.selectbox("📍 Seller Type", ["Dealer", "Individual"])
        transmission = st.selectbox("⚙️ Transmission Type", ["Manual", "Automatic"])

# Encoding
fuel_dict = {"Petrol": 2, "Diesel": 1, "CNG": 0}
seller_dict = {"Dealer": 0, "Individual": 1}
trans_dict = {"Manual": 1, "Automatic": 0}

encoded_fuel = fuel_dict[fuel]
encoded_seller = seller_dict[seller]
encoded_transmission = trans_dict[transmission]

# Predict Button
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 Estimate Car Value"):
    input_data = np.array([[present_price,
                            kms_driven,
                            encoded_fuel,
                            encoded_seller,
                            encoded_transmission,
                            owner,
                            car_age]])

    prediction = model.predict(input_data)
    
    st.markdown(f"""
        <div class='prediction-container'>
            <h3>Estimated Market Value</h3>
            <h1 style='color: #4CAF50;'>₹ {prediction[0]:.2f} Lakhs</h1>
            <p>Ready to sell? Get your quote today.</p>
        </div>
    """, unsafe_allow_html=True)
    
    if prediction[0] < 0:
        st.warning("⚠️ The estimated price is negative. Please check your inputs.")

# Sidebar
with st.sidebar:
    st.title("About AutoValue")
    st.info("AutoValue uses advanced Machine Learning regression to predict car prices with high accuracy.")
    st.write("🔧 **Version:** 1.0.0")
    st.write("📊 **Model:** Random Forest Regression")
    st.divider()
    st.markdown("Developed by Antigravity AI")