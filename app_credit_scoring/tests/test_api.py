import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from api.main import app

def test_health_and_validation():
 c=TestClient(app); assert c.get('/health').status_code==200; assert c.post('/predict',json={}).status_code==422; assert c.get('/models/no-such-model').status_code==404

def test_data_info():
 c=TestClient(app); r=c.get('/data/info'); assert r.status_code==200; assert r.json()['target']=='loan_status'

def test_train_predict_batch_threshold_and_persistence(tmp_path, monkeypatch):
 import api.main as service
 monkeypatch.setattr(service,'MODEL_DIR',tmp_path)
 service.MODELS.clear()
 c=TestClient(app)
 trained=c.post('/train',json={'name':'api_test_rf','model_type':'random_forest','params':{'n_estimators':8,'max_depth':4}})
 assert trained.status_code==200,trained.text
 applicant={'person_age':30,'person_income':65000,'person_home_ownership':'RENT','person_emp_length':5,'loan_intent':'PERSONAL','loan_grade':'B','loan_amnt':12000,'loan_int_rate':11.5,'loan_percent_income':0.18,'cb_person_default_on_file':'N','cb_person_cred_hist_length':7}
 single=c.post('/predict',json={'model_name':'api_test_rf','applicant':applicant,'threshold':.5})
 assert single.status_code==200 and 'explanation' in single.json()
 assert single.json()['explanation']['values']
 batch=c.post('/predict/batch',json={'model_name':'api_test_rf','applicants':[applicant,applicant]})
 assert batch.status_code==200 and batch.json()['count']==2
 opt=c.post('/optimize-threshold',json={'model_name':'api_test_rf','false_negative_cost':10000,'false_positive_cost':1500})
 assert opt.status_code==200 and 0.05<=opt.json()['optimal_threshold']<=.95
 service.MODELS.clear()
 with TestClient(app) as fresh:
  assert fresh.get('/models/api_test_rf').status_code==200
 assert c.delete('/models/api_test_rf').status_code==200
