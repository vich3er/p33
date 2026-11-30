import streamlit as st
from api_client import APIClient
st.set_page_config(page_title="Credit Risk & XAI",page_icon="📊",layout="wide")
api=APIClient()
st.title("Credit Risk Scoring & Explainable AI")
st.caption("A REST-backed demonstration of credit risk modelling, financial thresholding and applicant-level explanations.")
try:
    h=api.health(); info=api.data_info()
    a,b,c=st.columns(3); a.metric("API status",h["status"]); b.metric("Dataset rows",f"{info['shape'][0]:,}"); c.metric("Loaded models",len(h["loaded_models"]))
    st.write("Use the pages in the sidebar to explore the data, train models, optimize decision costs, compare saved models and score applicants.")
    st.subheader("Available models"); st.dataframe(api.models(),use_container_width=True)
except Exception as e: st.error(f"Cannot reach FastAPI service: {e}. Start it with `uvicorn api.main:app --reload` from the project root.")
