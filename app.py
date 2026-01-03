import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.markdown(
    """
    <style>
    .stApp {
        background-color: #fff8dc;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.set_page_config(
    page_title="Gold Price Prediction",
    page_icon="💰",
    layout="centered")

st.title("💰 Gold Price Prediction App")
st.write("Predict **physical gold price** based on required grams")

df = pd.read_csv("gold.csv")



model = LinearRegression()

X= df[["gram"]]
Y= df[["price"]]


model.fit(X,Y)



st.header(" Enter Gold Quantity")



input_type = st.radio(
    "Choose input method",
    ["Number Input", "Slider"]
)

if input_type == "Number Input":
    gram = st.number_input(
        "Enter required gold (in grams)",
        min_value=1.0,
        max_value=1000.0
    )
else:
    gram = st.slider(
        "Select gold quantity (in grams)",
        min_value=1.0,
        max_value=1000.0
    )
pred=model.predict([[gram]])

st.markdown("""
<style>
/* Button color */
div.stButton > button {
    background-color: #d4af37; /* gold color */
    color: black;
    font-size: 18px;
    padding: 10px 24px;
    border-radius: 8px;
    border: none;
}

/* Button hover effect */
div.stButton > button:hover {
    background-color: #b8962e;
    color: white;
}
</style>
""", unsafe_allow_html=True)



if st.button("🔮 Predict Price"):
    st.subheader("💵 Estimated Gold Price:")
    st.header(pred[0])




st.sidebar.header("🔧 App Controls")

st.markdown("""
<style>
/* Underline the sidebar header */
[data-testid="stSidebar"] h2 {
    border-bottom: 2px solid #003366;  /* navy blue underline */
    padding-bottom: 5px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
### ℹ️ About This App
This app is built on **current gold price data** and predicts physical gold prices
based on grams selected by the user.
""")

st.markdown("""
<style>
/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #ffecb3;  /* light beige / cream */
    padding: 20px;
}

/* Sidebar headers color */
[data-testid="stSidebar"] h1, 
[data-testid="stSidebar"] h2, 
[data-testid="stSidebar"] h3 {
    color: #003366;  /* navy blue */
}

/* Sidebar links / markdown text color */
[data-testid="stSidebar"] p, 
[data-testid="stSidebar"] span {
    color: #333333;  /* dark grey */
}
</style>
""", unsafe_allow_html=True)


st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Machine Learning")
