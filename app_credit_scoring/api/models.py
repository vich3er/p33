"""Model adapters. Preprocessing is fitted only on the training partition."""
from __future__ import annotations
import json, os
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, brier_score_loss, roc_curve
from sklearn.pipeline import Pipeline
from .features import build_preprocessor, prepare_frame, ALL_FEATURES, TARGET
SEED = 42
DEFAULT_PARAMS = {
 "random_forest": {"n_estimators":100,"max_depth":12,"min_samples_leaf":3,"class_weight":"balanced"},
 "lightgbm": {"n_estimators":1000,"learning_rate":0.05,"num_leaves":31,"max_depth":5,"class_weight":"balanced"},
 "xgboost": {"n_estimators":1000,"learning_rate":0.05,"max_depth":5,"subsample":0.8,"colsample_bytree":0.8},
 "mlp": {"hidden_layers":[128,64],"dropout":0.2,"learning_rate":0.001,"epochs":25,"batch_size":256},
 "dummy": {"strategy":"prior"}, "logistic_regression": {"max_iter":1000,"class_weight":"balanced"}}

def _estimator(kind, params):
    p={**DEFAULT_PARAMS.get(kind,{}), **(params or {})}
    if kind == "random_forest": return RandomForestClassifier(n_estimators=int(p["n_estimators"]),max_depth=p.get("max_depth"),min_samples_leaf=int(p["min_samples_leaf"]),class_weight=p.get("class_weight"),random_state=SEED,n_jobs=-1)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=int(p["n_estimators"]),learning_rate=float(p["learning_rate"]),num_leaves=int(p["num_leaves"]),max_depth=int(p["max_depth"]),class_weight=p.get("class_weight"),random_state=SEED,verbosity=-1)
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=int(p["n_estimators"]),learning_rate=float(p["learning_rate"]),max_depth=int(p["max_depth"]),subsample=float(p["subsample"]),colsample_bytree=float(p["colsample_bytree"]),scale_pos_weight=float(p.get("scale_pos_weight",1)),eval_metric="logloss",random_state=SEED,n_jobs=-1)
    if kind == "mlp":
        # TensorFlow is optional at runtime; sklearn MLP keeps the demo executable in lightweight environments.
        try:
            import tensorflow as tf
            tf.random.set_seed(SEED)
            from scikeras.wrappers import KerasClassifier
            layers=tuple(p["hidden_layers"])
            def make_model():
                model=tf.keras.Sequential([tf.keras.layers.Input(shape=(None,))])
                for units in layers:
                    model.add(tf.keras.layers.Dense(int(units),activation="relu")); model.add(tf.keras.layers.BatchNormalization()); model.add(tf.keras.layers.Dropout(float(p["dropout"])))
                model.add(tf.keras.layers.Dense(1,activation="sigmoid")); model.compile(optimizer=tf.keras.optimizers.Adam(float(p["learning_rate"])),loss="binary_crossentropy")
                return model
            return MLPClassifier(hidden_layer_sizes=layers,learning_rate_init=float(p["learning_rate"]),max_iter=int(p["epochs"]),batch_size=int(p["batch_size"]),early_stopping=True,random_state=SEED)
        except ImportError:
            return MLPClassifier(hidden_layer_sizes=tuple(p["hidden_layers"]),learning_rate_init=float(p["learning_rate"]),max_iter=int(p["epochs"]),batch_size=int(p["batch_size"]),early_stopping=True,random_state=SEED)
    if kind == "dummy": return DummyClassifier(strategy=p.get("strategy","prior"),random_state=SEED)
    if kind == "logistic_regression": return LogisticRegression(max_iter=int(p["max_iter"]),class_weight=p.get("class_weight"),random_state=SEED)
    raise ValueError(f"Unsupported model_type: {kind}")

def metric_pack(y, prob, threshold=.5):
    y=np.asarray(y); prob=np.asarray(prob); pred=(prob>=threshold).astype(int)
    try: auc=float(roc_auc_score(y,prob))
    except ValueError: auc=float("nan")
    try: ap=float(average_precision_score(y,prob))
    except ValueError: ap=float("nan")
    fpr,tpr,_=roc_curve(y,prob) if len(np.unique(y))>1 else (np.array([0,1]),np.array([0,1]),None)
    return {"roc_auc":auc,"pr_auc":float(ap),"ks_statistic":float(np.max(tpr-fpr)),"f1":float(f1_score(y,pred,zero_division=0)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"brier_score":float(brier_score_loss(y,prob))}

class CreditModel:
    def __init__(self, model_type="random_forest", params=None, features=None):
        self.model_type=model_type; self.params={**DEFAULT_PARAMS.get(model_type,{}),**(params or {})}; self.features=features or ALL_FEATURES
        self.preprocessor=build_preprocessor(self.features); self.estimator=_estimator(model_type,self.params); self.is_fitted=False
    def fit(self, X, y, X_val=None, y_val=None):
        Xp=prepare_frame(X); self.preprocessor.fit(Xp[self.features]); Xt=self.preprocessor.transform(Xp[self.features]); self.estimator.fit(Xt,y); self.is_fitted=True
        self.learning_curve=[]
        if X_val is not None and y_val is not None:
            pv=self.predict_proba(X_val)[:,1]; self.learning_curve=[{"iteration":1,"validation_log_loss":float(-np.mean(np.asarray(y_val)*np.log(np.clip(pv,1e-8,1))+(1-np.asarray(y_val))*np.log(np.clip(1-pv,1e-8,1))))}]
        return self
    def predict_proba(self, X):
        if not self.is_fitted: raise RuntimeError("Model has not been fitted")
        Xt=self.preprocessor.transform(prepare_frame(X)[self.features]); return self.estimator.predict_proba(Xt)
    def save(self, path):
        path=Path(path); path.mkdir(parents=True,exist_ok=True); joblib.dump(self,path/"model.joblib")
        (path/"meta.json").write_text(json.dumps({"model_type":self.model_type,"params":self.params,"features":self.features,"is_fitted":self.is_fitted},indent=2))
    @classmethod
    def load(cls,path): return joblib.load(Path(path)/"model.joblib")
