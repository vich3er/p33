import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from api.features import clean_data, engineer_features, build_preprocessor, ALL_FEATURES

def sample():
 return pd.DataFrame([{"person_age":20,"person_income":50000,"person_home_ownership":"RENT","person_emp_length":2.,"loan_intent":"PERSONAL","loan_grade":"B","loan_amnt":10000,"loan_int_rate":10.,"loan_status":0,"loan_percent_income":.2,"cb_person_default_on_file":"N","cb_person_cred_hist_length":3},{"person_age":25,"person_income":60000,"person_home_ownership":"NEW","person_emp_length":None,"loan_intent":"MEDICAL","loan_grade":"C","loan_amnt":5000,"loan_int_rate":None,"loan_status":1,"loan_percent_income":.1,"cb_person_default_on_file":"Y","cb_person_cred_hist_length":5}])
def test_clean_filters_anomalies():
 d=pd.concat([sample(),sample().assign(person_age=101),sample().assign(person_emp_length=61)]); assert len(clean_data(d))==2

def test_ratios_and_safe_values():
 d=engineer_features(sample()); assert np.isfinite(d.loc[0,'income_to_loan_ratio']); assert d.loc[0,'estimated_annual_interest']==1000

def test_preprocessor_unseen_categories_and_missing():
 d=engineer_features(sample()); p=build_preprocessor(ALL_FEATURES); p.fit(d.iloc[:1][ALL_FEATURES]); out=p.transform(d.iloc[1:][ALL_FEATURES]); assert out.shape[0]==1

def test_split_transformer_is_train_fitted_only():
 d=engineer_features(sample()); p=build_preprocessor(ALL_FEATURES); p.fit(d.iloc[:1][ALL_FEATURES]); assert p.named_transformers_['num'].named_steps['imputer'].statistics_[0]==20
