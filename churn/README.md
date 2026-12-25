# Customer Churn Prediction System

Predicts which telecom customers are likely to leave and explains why.

**Stack:** pandas, scikit-learn, XGBoost, SHAP, FastAPI, React (Vite), Docker.
**Data:** IBM Telco Customer Churn, 7,043 customers
(https://github.com/IBM/telco-customer-churn-on-icp4d).

## Run with Docker
    docker compose up --build
Dashboard: http://localhost:3000, API docs: http://localhost:8000/docs
The first build trains the models, so it takes a few minutes.

## Run without Docker
Needs Python 3.12+ and Node 22+. Run from the project root.

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements-dev.txt
    python -m ml.train                 # creates models/ and reports/
    uvicorn backend.main:app --reload  # API on port 8000

In a second terminal:

    cd frontend
    npm install
    npm run dev                        # http://localhost:5173

Tests (after training): `python -m pytest`
On macOS, XGBoost also needs `brew install libomp`.

## Layout
    data/                raw dataset
    ml/features.py       cleaning and feature engineering
    ml/eda.py            charts and summary statistics
    ml/train.py          comparison, tuning, evaluation, SHAP
    ml/explain.py        SHAP per original feature
    backend/main.py      FastAPI endpoints
    frontend/src/        React dashboard
    reports/             metrics, EDA results and figures

## Method
1. **Cleaning:** 11 blank `TotalCharges` values (new customers) set to 0.
2. **EDA:** churn rate by contract, internet service, payment method, tenure and tech support;
   distributions, correlation heatmap.
3. **Features:** average monthly spend, charge change, number of add-on services,
   tenure group, auto-pay flag.
4. **Split:** 80/20, stratified. Test data is not used for model or threshold selection.
5. **Models:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost,
   compared with 5-fold cross-validation.
6. **Tuning:** randomized search, 20 candidates per model, scored by ROC-AUC.
7. **Imbalance (about 27% churn):** the decision threshold is chosen to maximise F1 on
   out-of-fold training predictions. No SMOTE or class weights.
8. **Explanations:** SHAP values in log-odds; positive values raise churn risk.

## Results (test set)
Tuned XGBoost: ROC-AUC 0.847, recall 73.0%, precision 56.9%, F1 0.639, accuracy 78.1%.

The top models are very close (cross-validated AUC within about 0.005, smaller than the
variation between folds). Logistic Regression would be a sound simpler choice.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | /health | status |
| GET | /metrics | model results |
| GET | /eda | dataset summary |
| POST | /predict | one customer, with SHAP explanation |
| POST | /predict/batch | list of customers |

## Limitations
- One snapshot of one company's data; there is no time dimension.
- SHAP shows what drives the model's prediction, not what causes churn.
- No login or rate limiting: add these before exposing the API publicly.
