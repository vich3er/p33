"""HTTP-only client shared by Streamlit and notebook consumers."""
import os
import requests
class APIClient:
    def __init__(self, base_url=None, timeout=120):
        self.base_url=(base_url or os.getenv("CREDIT_API_URL","http://localhost:8000")).rstrip("/"); self.timeout=timeout
    def _request(self, method, path, **kwargs):
        r=requests.request(method,self.base_url+path,timeout=self.timeout,**kwargs)
        r.raise_for_status(); return r.json()
    def health(self): return self._request("GET","/health")
    def data_info(self): return self._request("GET","/data/info")
    def train(self, **payload): return self._request("POST","/train",json=payload)
    def models(self): return self._request("GET","/models")
    def model(self,name): return self._request("GET",f"/models/{name}")
    def delete_model(self,name): return self._request("DELETE",f"/models/{name}")
    def predict(self, **payload): return self._request("POST","/predict",json=payload)
    def predict_batch(self, **payload): return self._request("POST","/predict/batch",json=payload)
    def optimize_threshold(self, **payload): return self._request("POST","/optimize-threshold",json=payload)
