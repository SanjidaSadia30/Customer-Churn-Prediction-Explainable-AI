# Customer Churn Prediction & Explainable AI

An end-to-end machine learning project that predicts customer churn for an e-commerce platform and pairs each prediction with a clear explanation and a recommended retention action — not just a churn probability, but the *why* behind it and *what to do next*.

**Dataset:** [E-Commerce Customer Churn Analysis and Prediction (Kaggle)](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)

## 🎯 Project Overview

Losing customers costs more than keeping them — acquiring a new customer is far more expensive than retaining an existing one. This project doesn't stop at just predicting churn — it builds a full pipeline that predicts *who* is likely to churn, explains *why* using **SHAP**, and recommends a specific retention action for each at-risk customer.

## 🔗 Live App

Try the app here: **[Live Demo](your-streamlit-link)**

*(may take a few seconds to wake up if inactive)*

## Workflow

1. Data cleaning (missing values, duplicate categories, typo fixes)
2. Exploratory Data Analysis
3. Preprocessing pipeline (imputation, scaling, encoding)
4. Model training and comparison (Logistic Regression, Random Forest, XGBoost, LightGBM)
5. Hyperparameter tuning (XGBoost)
6. Model explainability with **SHAP**
7. Feature selection experiments (full features vs. top SHAP features vs. reduced business features)
8. Deployment via Streamlit

## Feature Set Experiments

Three versions of the tuned XGBoost model were trained and compared:

- **Full feature set** — all available features
- **Top SHAP features** — only the highest-ranked features by SHAP importance
- **Business-friendly feature set** — a smaller, simplified set of 8 features chosen for an easier user-input experience in the app

The reduced business-feature model made the app input simpler, but its performance was noticeably weaker than the full model. Since prediction quality mattered more than input convenience, the **full-feature XGBoost model** was selected for deployment.

## Explainable AI (SHAP)

Model predictions are not left as a black box. **SHAP (SHapley Additive exPlanations)** is used to make the model **explainable** — showing exactly which features push a customer's churn risk up or down, both globally (across all customers) and individually (per customer).

**Impact Direction (Beeswarm)**

![SHAP Beeswarm Plot](screenshots/shap_beeswarm.png)

**Global Feature Importance**

![SHAP Global Feature Importance](screenshots/shap_bar.png)


## Retention Action Engine

Raw predictions aren't very actionable on their own. A rule-based layer sits on top of the model output — it classifies each customer into **Low / Medium / High** risk, identifies their top churn drivers from SHAP values, and maps those drivers to a specific recommended retention action.

![Retention Action Table](screenshots/retention_table.png)

## Deployment

The final model was deployed as an interactive **Streamlit** application for real-time prediction and explanation.

![Streamlit App](screenshots/app_screenshot.png)

## 🛠️ Tools & Technologies

* **Language:** Python
* **Machine Learning & Analysis:** Scikit-Learn, XGBoost, Pandas, NumPy, SHAP
* **Web App Framework:** Streamlit
* **Visualization:** Matplotlib, Seaborn
* **Environment:** VS Code & Kaggle

## How to Run

1. Clone or download this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `streamlit run app.py`

## File Structure

```
customer_churn_app/
├── models/
│   ├── final_churn_model_full.pkl
│   └── preprocessor.pkl
├── views/
│   └── ui_components.py
├── screenshots/
│   ├── shap_bar.png
│   ├── shap_beeswarm.png
│   ├── retention_table.png
│   └── app_screenshot.png
├── app.py
└── requirements.txt
```
