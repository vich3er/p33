import streamlit as st, pandas as pd, json
from api_client import APIClient
st.title("Real-Time Scoring & XAI"); api=APIClient(); models=api.models()
if not models: st.warning("Train a model first.")
else:
 name=st.selectbox("Model",[m['name'] for m in models]); threshold=st.slider("Decision threshold",.05,.95,.5,.01); mode=st.radio("Mode",["Single applicant","Batch CSV"])
 if mode=="Single applicant":
  with st.form("applicant"):
   c1,c2=st.columns(2)
   age=c1.number_input("Age",18,100,30); income=c2.number_input("Annual income",1,10000000,60000); home=c1.selectbox("Home ownership",["RENT","OWN","MORTGAGE","OTHER"]); emp=c2.number_input("Employment length",0.,60.,5.); intent=c1.selectbox("Loan intent",["EDUCATION","MEDICAL","VENTURE","PERSONAL","DEBTCONSOLIDATION","HOMEIMPROVEMENT"]); grade=c2.selectbox("Loan grade",list("ABCDEFG")); amount=c1.number_input("Loan amount",1,1000000,10000); rate=c2.number_input("Interest rate (%)",0.,40.,12.); pct=c1.number_input("Loan percent income",0.,2.,.2); default=c2.selectbox("Previous default on file",["N","Y"]); hist=c1.number_input("Credit history length",0,80,5); submit=st.form_submit_button("Score applicant")
  if submit:
   a={"person_age":age,"person_income":income,"person_home_ownership":home,"person_emp_length":emp,"loan_intent":intent,"loan_grade":grade,"loan_amnt":amount,"loan_int_rate":rate,"loan_percent_income":pct,"cb_person_default_on_file":default,"cb_person_cred_hist_length":hist}
   try:
    r=api.predict(model_name=name,applicant=a,threshold=threshold); x,y,z=st.columns(3); x.metric("Default probability",f"{r['default_probability']:.1%}"); y.metric("Credit score",r['credit_score']); z.metric("Decision",r['decision']); st.write("Risk tier:",r['risk_tier']); st.bar_chart(pd.DataFrame(r['explanation']['values']).set_index('feature'))
   except Exception as e: st.error(str(e))
 else:
  f=st.file_uploader("Applicant CSV",type="csv")
  if f is not None:
   d=pd.read_csv(f)
   if st.button("Score batch"):
    try:
     r=api.predict_batch(model_name=name,applicants=d.to_dict(orient='records'),threshold=threshold); out=pd.DataFrame(r['results']); st.json(r['risk_summary']); st.dataframe(out,use_container_width=True); st.download_button("Download scored CSV",out.to_csv(index=False),"credit_scores.csv","text/csv")
    except Exception as e: st.error(str(e))
