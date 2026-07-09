import streamlit as st
st.title("ENERGIE PREDICTION")
from tensorflow.keras.models import load_model
@st.cache_resource
def load_my_model():
    return load_model('../models/lstm_model.keras')
model = load_my_model()
import pandas as pd
import numpy as np
@st.cache_data
def load_data():
    df=pd.read_csv('../data/raw/AEP_hourly.csv')
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df.set_index('Datetime', inplace=True)
    df.sort_index(inplace=True)
    return df
df=load_data()
import joblib
@st.cache_resource
def load_scaler():
    return joblib.load('../models/scaler.pkl')
scaler = load_scaler()
scaled_data=scaler.transform(df[['AEP_MW']])
def create_sequences(data, seq_length=24):
    X,Y = [],[]
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        Y.append(data[i + seq_length])
    return np.array(X), np.array(Y)
X, Y = create_sequences(scaled_data)
predictions = model.predict(X)
predections_mw = scaler.inverse_transform(predictions)
st.line_chart({
    "Actual": df["AEP_MW"].values[24:24+500],
    "Predicted": predections_mw.flatten()[:500]
})