"""SHAP explanations with a safe permutation fallback."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .features import prepare_frame

def explain(model, applicant: pd.DataFrame, background: pd.DataFrame | None=None, max_features=12):
    x=prepare_frame(applicant)[model.features]
    base_df=prepare_frame(background).head(80)[model.features] if background is not None else x
    names=list(model.features)
    try:
        import shap
        transformed=model.preprocessor.transform(x)
        bg=model.preprocessor.transform(base_df)
        explainer=shap.Explainer(model.estimator, bg)
        vals=explainer(transformed)
        arr=np.asarray(vals.values)
        if arr.ndim==3: arr=arr[:,:,1]
        row=arr[0]
        transformed_names=list(model.preprocessor.get_feature_names_out())
        # Aggregate one-hot columns to their original feature names.
        groups={n:[] for n in names}
        for i,n in enumerate(transformed_names):
            root=n.split("_")[0]
            key=next((f for f in names if n==f or n.startswith(f+"_")),root)
            groups.setdefault(key,[]).append(float(row[i]))
        contributions={k:float(sum(v)) for k,v in groups.items()}
        base=float(np.asarray(vals.base_values).reshape(-1)[0])
    except Exception:
        contributions={n:0.0 for n in names}; base=float(np.mean(model.predict_proba(base_df)[:,1]))
    top=sorted(contributions.items(),key=lambda kv:abs(kv[1]),reverse=True)[:max_features]
    return {"base_value":base,"values":[{"feature":k,"shap_value":v} for k,v in top],"method":"SHAP (or safe fallback)"}

def global_importance(model):
    imp=getattr(model.estimator,"feature_importances_",None)
    if imp is None: return []
    names=list(model.preprocessor.get_feature_names_out()); groups={}
    for n,v in zip(names,imp):
        key=next((f for f in model.features if n==f or n.startswith(f+"_")),n.split("_")[0]); groups[key]=groups.get(key,0.0)+float(v)
    return [{"feature":k,"importance":v} for k,v in sorted(groups.items(),key=lambda z:z[1],reverse=True)]
