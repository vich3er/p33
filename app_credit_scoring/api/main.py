from __future__ import annotations
import json, logging, os
from pathlib import Path
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from sklearn.model_selection import train_test_split
from .features import clean_data, TARGET, ALL_FEATURES, CATEGORICAL_OPTIONS
from .models import CreditModel, metric_pack, DEFAULT_PARAMS
from .explainer import explain, global_importance
from .schemas import TrainRequest, PredictRequest, BatchRequest, ThresholdRequest

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"data"/"credit_risk_dataset.csv"; MODEL_DIR=Path(os.getenv("MODEL_DIR",ROOT/"models")); MODEL_DIR.mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO); log=logging.getLogger("credit-risk-api")
app=FastAPI(title="Credit Risk Scoring & Explainable AI",version="1.0.0")
MODELS={}
def get_model(name):
    if name in MODELS: return MODELS[name]
    path=MODEL_DIR/name
    if path.exists() and (path/"model.joblib").exists():
        MODELS[name]=CreditModel.load(path); return MODELS[name]
    raise HTTPException(404,detail=f"Unknown model: {name}")
def load_splits():
    df=clean_data(pd.read_csv(DATA)); X=df.drop(columns=[TARGET]); y=df[TARGET]
    Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=.30,stratify=y,random_state=42)
    Xv,Xte,yv,yte=train_test_split(Xtmp,ytmp,test_size=.50,stratify=ytmp,random_state=42)
    return (Xtr,ytr),(Xv,yv),(Xte,yte),df
@app.on_event("startup")
def startup():
    for p in MODEL_DIR.iterdir():
        if p.is_dir() and (p/"model.joblib").exists():
            try: MODELS[p.name]=CreditModel.load(p)
            except Exception: log.exception("Could not load model %s",p.name)
@app.get("/health")
def health(): return {"status":"ok","loaded_models":list(MODELS)}
@app.get("/data/info")
def data_info():
    *_,df=load_splits()
    return {"shape":list(df.shape),"target":"loan_status","target_distribution":{str(k):int(v) for k,v in df[TARGET].value_counts().items()},"missing":{k:int(v) for k,v in df.isna().sum().items()},"features":ALL_FEATURES,"categorical_options":CATEGORICAL_OPTIONS,"hyperparameters":DEFAULT_PARAMS}
@app.post("/train")
def train(req:TrainRequest):
    if req.model_type not in DEFAULT_PARAMS: raise HTTPException(422,detail="Unsupported model_type")
    try:
        (Xtr,ytr),(Xv,yv),(Xte,yte),_=load_splits(); model=CreditModel(req.model_type,req.params,req.features); model.fit(Xtr,ytr,Xv,yv)
        metrics={"train":metric_pack(ytr,model.predict_proba(Xtr)[:,1]),"validation":metric_pack(yv,model.predict_proba(Xv)[:,1]),"test":metric_pack(yte,model.predict_proba(Xte)[:,1])}
        model.save(MODEL_DIR/req.name); (MODEL_DIR/req.name/"metrics.json").write_text(json.dumps(metrics,indent=2)); MODELS[req.name]=model
        return {"name":req.name,"model_type":req.model_type,"metrics":metrics,"learning_curve":model.learning_curve,"global_importance":global_importance(model)}
    except HTTPException: raise
    except Exception as e: log.exception("Training failed"); raise HTTPException(422,detail=str(e))
@app.get("/models")
def models():
    return [{"name":n,"model_type":m.model_type,"features":m.features} for n,m in MODELS.items()]
@app.get("/models/{name}")
def model_detail(name:str):
    m=get_model(name); path=MODEL_DIR/name; metrics=json.loads((path/"metrics.json").read_text()) if (path/"metrics.json").exists() else {}
    return {"name":name,"model_type":m.model_type,"params":m.params,"features":m.features,"metrics":metrics}
@app.delete("/models/{name}")
def delete_model(name:str):
    if name not in MODELS and not (MODEL_DIR/name).exists(): raise HTTPException(404,detail="Unknown model")
    MODELS.pop(name,None); import shutil; shutil.rmtree(MODEL_DIR/name,ignore_errors=True); return {"deleted":True}
def _score(model, applicant, threshold, background):
    x=pd.DataFrame([applicant]); prob=float(model.predict_proba(x)[0,1]); score=int(round(850-550*prob)); tier="Low" if prob<.15 else "Medium" if prob<.35 else "High"
    decision="Approve" if prob<threshold*.7 else "Manual Review" if prob<threshold else "Reject"
    return {"default_probability":prob,"credit_score":score,"risk_tier":tier,"decision":decision,"explanation":explain(model,x,background)}
@app.post("/predict")
def predict(req:PredictRequest):
    m=get_model(req.model_name); (_, _),(_, _),(_, _),df=load_splits(); return _score(m,req.applicant.model_dump(),req.threshold,df.drop(columns=[TARGET]))
@app.post("/predict/batch")
def predict_batch(req:BatchRequest):
    m=get_model(req.model_name); X=pd.DataFrame([a.model_dump() for a in req.applicants]); probs=m.predict_proba(X)[:,1]; out=[]
    for a,p in zip(req.applicants,probs):
        score=int(round(850-550*float(p))); tier="Low" if p<.15 else "Medium" if p<.35 else "High"; dec="Approve" if p<req.threshold*.7 else "Manual Review" if p<req.threshold else "Reject"
        out.append({**a.model_dump(),"default_probability":float(p),"credit_score":score,"risk_tier":tier,"decision":dec})
    return {"count":len(out),"results":out,"risk_summary":pd.Series([r["risk_tier"] for r in out]).value_counts().to_dict()}
@app.post("/optimize-threshold")
def optimize(req:ThresholdRequest):
    m=get_model(req.model_name); (Xtr,ytr),(Xv,yv),_,_=load_splits(); p=m.predict_proba(Xv)[:,1]; rows=[]
    for t in np.linspace(.05,.95,91):
        pred=p>=t; fn=int(((np.asarray(yv)==1)&(~pred)).sum()); fp=int(((np.asarray(yv)==0)&pred).sum()); loss=fn*req.false_negative_cost+fp*req.false_positive_cost
        rows.append({"threshold":round(float(t),2),"loss":float(loss),"precision":float(((pred)&(np.asarray(yv)==1)).sum()/max(pred.sum(),1)),"recall":float(((pred)&(np.asarray(yv)==1)).sum()/max((np.asarray(yv)==1).sum(),1)),"approval_rate":float((~pred).mean())})
    best=min(rows,key=lambda r:r["loss"]); return {"optimal_threshold":best["threshold"],"optimal":best,"curve":rows}
