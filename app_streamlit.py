import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

st.title("📊 Decision Tree - Prediction App")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("data.csv")

# Asumsi kolom target adalah kolom terakhir
target_col = df.columns[-1]

# Pisahkan fitur dan target
X = df.drop(columns=[target_col])
y = df[target_col]

# Encode categorical features
encoders = {}
X_enc = X.copy()
for col in X.columns:
    if X[col].dtype == 'object' or str(X[col].dtype).startswith("category"):
        le = LabelEncoder()
        X_enc[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

# Encode target
target_encoder = None
if y.dtype == 'object' or str(y.dtype).startswith("category"):
    target_encoder = LabelEncoder()
    y_enc = target_encoder.fit_transform(y.astype(str))
else:
    y_enc = y.values

# -----------------------------
# Train model (langsung saat app dijalankan)
# -----------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X_enc, y_enc)

# -----------------------------
# UI Input Form
# -----------------------------
st.write("Dataset preview:")
st.dataframe(df.head())

st.sidebar.header("Input features")

input_data = {}
for col in X.columns:
    if df[col].dtype == 'object' or str(df[col].dtype).startswith("category"):
        opts = df[col].astype(str).unique().tolist()
        val = st.sidebar.selectbox(col, opts)
        input_data[col] = val
    else:
        minv = float(df[col].min())
        maxv = float(df[col].max())
        meanv = float(df[col].mean())
        val = st.sidebar.number_input(col, value=meanv, min_value=minv, max_value=maxv)
        input_data[col] = val

# -----------------------------
# Prediction
# -----------------------------
if st.sidebar.button("Predict"):
    X_new = pd.DataFrame([input_data])
    # Encode categorical
    for c, enc in encoders.items():
        if c in X_new.columns:
            X_new[c] = enc.transform(X_new[c].astype(str))
    pred = model.predict(X_new)
    if target_encoder is not None:
        pred_label = target_encoder.inverse_transform(pred)[0]
    else:
        pred_label = str(pred[0])
    st.success(f"🎯 Predicted: {pred_label}")
