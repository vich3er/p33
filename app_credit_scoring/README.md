# Credit Scoring & Explainable AI Demo

A multi-page Streamlit credit-risk dashboard, separate FastAPI model service, and REST-only notebook client. The project is designed as an educational/demo system, **not a production lending or adverse-action decision system**. Validate fairness, legal compliance, calibration, security, monitoring, and adverse-action reason requirements before any real deployment.

## Architecture

- `api/`: feature engineering, train-only preprocessing, model adapters, SHAP explanations, Pydantic schemas, and REST endpoints.
- `streamlit_app/`: multipage user interface. It calls FastAPI through its local `api_client.py`; it does not import training code or load model files.
- `notebooks/client_demo.ipynb`: REST client demonstration only.
- `data/`: immutable source CSV.
- `models/<name>/`: persistent model, metadata and evaluation metrics.

## Data and leakage controls

Target: `loan_status` (0 non-default, 1 default). The source contains 32,581 rows and 12 columns; `person_emp_length` has 895 missing values and `loan_int_rate` has 3,116. Loading filters `person_age > 100`, `person_emp_length > 60`, and target values outside `{0,1}`. The source file is never modified. Features include the seven numerical and four categorical source predictors plus five ratios: income/loan, employment/age, credit-history/age, estimated annual interest, and interest/income. Denominators add one to avoid division by zero. Infinite results become missing values.

A fixed-seed (42) stratified 70%/15%/15% train/validation/test split is created without cross-split shuffling. Each model's `ColumnTransformer` is fitted only on training data: median numerical imputation and standardization, plus most-frequent categorical imputation and one-hot encoding with unknown-category handling. The fitted transformer is persisted inside the model artifact.

## Setup (Python 3.11+)

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Windows: copy .env.example .env
```

## Run locally

From the `app_credit_scoring/` directory, start the API:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

In a second terminal:

```bash
streamlit run streamlit_app/app.py
```

Open `http://localhost:8501`; API docs are at `http://localhost:8000/docs`.

## Docker Compose

```bash
docker compose up --build
```

Streamlit is at port 8501 and FastAPI at port 8000. Models persist in the mounted `models/` folder; data is mounted read-only.

## Notebook

With the API running:

```bash
jupyter notebook notebooks/client_demo.ipynb
```

## Tests

```bash
pytest -v
```

## Example REST calls

Health:
```bash
curl http://localhost:8000/health
```
Train:
```bash
curl -X POST http://localhost:8000/train -H 'Content-Type: application/json' -d '{"name":"rf_demo","model_type":"random_forest","params":{"n_estimators":100,"max_depth":12}}'
```
List models:
```bash
curl http://localhost:8000/models
```
Single score:
```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"model_name":"rf_demo","threshold":0.5,"applicant":{"person_age":30,"person_income":65000,"person_home_ownership":"RENT","person_emp_length":5,"loan_intent":"PERSONAL","loan_grade":"B","loan_amnt":12000,"loan_int_rate":11.5,"loan_percent_income":0.18,"cb_person_default_on_file":"N","cb_person_cred_hist_length":7}}'
```
Threshold optimization:
```bash
curl -X POST http://localhost:8000/optimize-threshold -H 'Content-Type: application/json' -d '{"model_name":"rf_demo","false_negative_cost":10000,"false_positive_cost":1500}'
```

## Model notes and limitations

Algorithms supported by the adapter are Random Forest, LightGBM, XGBoost, MLP, Dummy baseline, and Logistic Regression. LightGBM/XGBoost early-stopping hooks and detailed per-iteration histories are not yet fully implemented in this compact demo; the API reports a validation log-loss checkpoint. The MLP uses scikit-learn's `MLPClassifier` fallback in lightweight environments; install TensorFlow and SciKeras and replace the fallback adapter for a native Keras `.keras` artifact workflow. SHAP is attempted first; a deterministic safe fallback is returned if the installed SHAP/model combination is incompatible. The current explanation output is intended for demonstration, and should not be presented as legally sufficient adverse-action reasons.

Risk bands and score scaling (300–850) are illustrative. The threshold optimizer uses validation predictions and user-specified false-negative/false-positive costs. Approval is represented as a simple threshold-based demonstration; policy rules should be independently validated.



## Automated tuning and training of all models

Start FastAPI in one terminal:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, from the project root with the virtual environment activated:

```bash
python train_and_tune.py
```

The script performs a deterministic randomized hyperparameter search for Random Forest,
LightGBM, XGBoost and MLP, selects each model's configuration using **validation PR-AUC**,
then trains a final saved model (`random_forest_tuned`, `lightgbm_tuned`,
`xgboost_tuned`, `mlp_tuned`). It also trains Logistic Regression and Dummy baselines.

To try five configurations per model:

```bash
python train_and_tune.py --trials 5
```

To select by validation ROC-AUC instead:

```bash
python train_and_tune.py --trials 5 --metric roc_auc
```

Results are written to `tuning_results.json`. Temporary search models are deleted after
the final model for that algorithm is trained. Test metrics are recorded for reporting
only and are not used to choose hyperparameters.

**Important implementation notes:** the current API's LightGBM/XGBoost adapter does not
implement validation-based early stopping, and the current `mlp` adapter uses
scikit-learn's `MLPClassifier` (not native Keras); its `dropout` parameter is not applied.
The search therefore tunes the parameters that the current implementation actually uses.
For rigorous model selection, consider repeated stratified cross-validation inside the
training partition and reserve the test partition for one final evaluation.
