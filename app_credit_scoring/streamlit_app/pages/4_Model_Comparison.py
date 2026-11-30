import streamlit as st, pandas as pd, plotly.express as px
from api_client import APIClient
st.title("Model Comparison"); api=APIClient(); rows=[]
for m in api.models():
 try:
  detail=api.model(m['name']); metrics=detail.get('metrics',{})
  for split,vals in metrics.items(): rows.append({"model":m['name'],"split":split,**vals})
 except Exception: pass
if rows:
 d=pd.DataFrame(rows); st.dataframe(d,use_container_width=True); metric=st.selectbox("Metric",["roc_auc","pr_auc","f1","precision","recall","brier_score"]); st.plotly_chart(px.bar(d,x='model',y=metric,color='split',barmode='group'),use_container_width=True)
else: st.info("No saved models with evaluation metrics yet. Train models first.")
