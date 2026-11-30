import streamlit as st, pandas as pd, plotly.express as px
from api_client import APIClient
st.title("Data Exploration")
api=APIClient()
try:
 info=api.data_info(); st.metric("Rows × columns",f"{info['shape'][0]:,} × {info['shape'][1]}")
 st.subheader("Target distribution"); st.bar_chart(pd.Series(info['target_distribution'],name="Applicants"))
 st.subheader("Missing values"); st.dataframe(pd.DataFrame.from_dict(info['missing'],orient='index',columns=['Missing']),use_container_width=True)
 st.caption("The source dataset is available to the API service; the UI intentionally does not load data or ML artifacts directly.")
except Exception as e: st.error(str(e))
