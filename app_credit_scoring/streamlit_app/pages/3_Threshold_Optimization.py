import streamlit as st, pandas as pd, plotly.express as px
from api_client import APIClient
st.title("Threshold & Cost Optimization"); api=APIClient(); models=api.models(); names=[m['name'] for m in models]
if not names: st.warning("Train a model first.")
else:
 name=st.selectbox("Model",names); fn=st.number_input("False Negative cost ($)",0,1000000,10000,step=500); fp=st.number_input("False Positive cost ($)",0,1000000,1500,step=100)
 if st.button("Optimize threshold"):
  try:
   r=api.optimize_threshold(model_name=name,false_negative_cost=fn,false_positive_cost=fp); st.metric("Optimal threshold",r['optimal_threshold']); d=pd.DataFrame(r['curve']); st.plotly_chart(px.line(d,x='threshold',y='loss',title='Financial loss by threshold'),use_container_width=True); st.dataframe(d,use_container_width=True)
  except Exception as e: st.error(str(e))
