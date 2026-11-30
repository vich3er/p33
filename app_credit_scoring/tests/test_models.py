import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from api.models import CreditModel

def data():
 d=pd.DataFrame([{"person_age":20+i,"person_income":50000+i*100,"person_home_ownership":"RENT","person_emp_length":2.,"loan_intent":"PERSONAL","loan_grade":"B","loan_amnt":10000,"loan_int_rate":10.,"loan_percent_income":.2,"cb_person_default_on_file":"N","cb_person_cred_hist_length":3} for i in range(30)]); return d,[0,1]*15

def test_fit_predict_save_load(tmp_path):
 X,y=data(); m=CreditModel('random_forest',{'n_estimators':10,'max_depth':3}); m.fit(X,y); p=m.predict_proba(X); assert p.min()>=0 and p.max()<=1; m.save(tmp_path/'demo'); loaded=CreditModel.load(tmp_path/'demo'); assert loaded.predict_proba(X).shape==(30,2)

def test_all_requested_model_adapters_fit_and_score():
 X,y=data()
 configs=[('lightgbm',{'n_estimators':8,'num_leaves':7,'max_depth':3}),('xgboost',{'n_estimators':8,'max_depth':3}),('mlp',{'hidden_layers':[8],'epochs':2,'batch_size':16})]
 for kind,params in configs:
  model=CreditModel(kind,params); model.fit(X,y); probs=model.predict_proba(X)[:,1]
  assert len(probs)==len(y) and (probs>=0).all() and (probs<=1).all()
