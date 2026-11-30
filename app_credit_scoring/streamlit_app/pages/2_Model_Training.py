import streamlit as st
from api_client import APIClient
st.title("Model Training")
api=APIClient(); info=api.data_info()
kind=st.selectbox("Algorithm",["random_forest","lightgbm","xgboost","mlp","dummy","logistic_regression"]); name=st.text_input("Saved model name",kind+"_demo")
with st.expander("Hyperparameters"):
 params={}
 if kind=="random_forest":
  params={"n_estimators":st.number_input("Trees",50,1500,100),"max_depth":st.number_input("Max depth",2,40,12),"min_samples_leaf":st.number_input("Min samples leaf",1,20,3),"class_weight":st.selectbox("Class weight",["balanced",None])}
 elif kind in ("lightgbm","xgboost"):
  params={"n_estimators":st.number_input("Estimators",50,2000,1000),"learning_rate":st.number_input("Learning rate",.001,.3,.05),"max_depth":st.number_input("Max depth",2,15,5)}
 if st.button("Train Model",type="primary"):
  with st.spinner("Training on the fixed training split..."):
   try:
    r=api.train(name=name,model_type=kind,params=params); st.success("Model trained and persisted"); st.json(r["metrics"]); st.dataframe(r.get("global_importance",[]))
   except Exception as e: st.error(str(e))
