import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor

# ---------------------------
# TITLE
# ---------------------------
st.title("🏠 House Price Prediction App")
st.write("Enter house details to predict price")

# ---------------------------
# CREATE DATA (same as training)
# ---------------------------
np.random.seed(42)

data = pd.DataFrame({
    "area": np.random.randint(500, 4000, 200),
    "bedrooms": np.random.randint(1, 5, 200),
    "bathrooms": np.random.randint(1, 4, 200),
    "age": np.random.randint(0, 30, 200),
    "location_score": np.random.randint(1, 10, 200)
})

data["price"] = (
    data["area"] * 3000 +
    data["bedrooms"] * 50000 +
    data["bathrooms"] * 30000 -
    data["age"] * 10000 +
    data["location_score"] * 80000 +
    np.random.randint(-50000, 50000, 200)
)

# ---------------------------
# TRAIN MODEL
# ---------------------------
X = data.drop("price", axis=1)
y = data["price"]

model = RandomForestRegressor()
model.fit(X, y)

# ---------------------------
# USER INPUT
# ---------------------------
st.sidebar.header("Enter Property Details")

area = st.sidebar.slider("Area (sq ft)", 500, 4000, 1500)
bedrooms = st.sidebar.slider("Bedrooms", 1, 5, 3)
bathrooms = st.sidebar.slider("Bathrooms", 1, 4, 2)
age = st.sidebar.slider("House Age", 0, 30, 5)
location = st.sidebar.slider("Location Score", 1, 10, 5)

# ---------------------------
# PREDICTION
# ---------------------------
input_data = np.array([[area, bedrooms, bathrooms, age, location]])

prediction = model.predict(input_data)

# ---------------------------
# OUTPUT
# ---------------------------
st.subheader("💰 Predicted House Price")
st.success(f"₹ {int(prediction[0]):,}")

# ---------------------------
# SHOW DATA
# ---------------------------
if st.checkbox("Show Dataset"):
    st.write(data.head())

# ---------------------------
# SIMPLE VISUAL
# ---------------------------
st.subheader("📊 Area vs Price")
st.scatter_chart(data[["area", "price"]])