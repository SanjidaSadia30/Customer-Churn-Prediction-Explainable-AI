import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
from views.ui_components import render_main_inputs, render_results

# Page Configuration
st.set_page_config(page_title="Customer Churn & Retention App", layout="wide")

# Custom CSS for Green Background (#f0fdf4) across the entire app page
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f0fdf4 !important;
    }
    section.main > div {
        background-color: #f0fdf4 !important;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# Small paragraph-style clean title heading
st.markdown(
    """
    <div style='margin-bottom: 15px;'>
        <p style='font-size: 18px; font-weight: 700; margin: 0; color: #0f172a;'>
            E-Commerce Customer Churn Prediction & Action Engine
        </p>
        <p style='color: #475569; font-size: 12px; margin: 3px 0 0 0;'>
            Fill in customer details below to analyze churn risk, view drivers, and get automated recommendations.
        </p>
    </div>
""",
    unsafe_allow_html=True,
)


# 1. Load Model & Preprocessor
@st.cache_resource
def load_artifacts():
    model_path = os.path.join("models", "final_churn_model_full.pkl")
    prep_path = os.path.join("models", "preprocessor.pkl")

    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    return model, preprocessor


# FIX (perf): SHAP TreeExplainer only depends on the trained model, so it's
# cached separately instead of being rebuilt on every single predict click.
@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


try:
    model, preprocessor = load_artifacts()
    explainer = load_explainer(model)
except Exception as e:
    st.error(f"Error loading model or preprocessor: {e}")
    st.stop()

# 2. Main Layout Split (1/3rd for Inputs, 2/3rd for Results)
left_col, right_col = st.columns([1, 2], gap="large")

with left_col:
    input_df, predict_clicked = render_main_inputs()


# 3. Helper Functions for Logic
def clean_feature_name(name):
    name = name.replace("mean_num__", "")
    name = name.replace("median_num__", "")
    name = name.replace("remainder__", "")
    name = name.replace("cat__", "")
    name = name.replace("_", " ")
    return name


def generate_retention_action(prob, shap_vals, feature_names):
    if prob < 0.30:
        return (
            "Low Risk",
            [],
            "No immediate retention action needed. Maintain standard customer engagement.",
        )

    ranked_indices = np.argsort(np.abs(shap_vals))[::-1]
    top_drivers = []

    for idx in ranked_indices:
        if shap_vals[idx] > 0:
            clean_name = clean_feature_name(feature_names[idx])
            top_drivers.append(clean_name)
        if len(top_drivers) == 2:
            break

    if prob >= 0.70:
        risk_status = "High Risk"
    else:
        risk_status = "Medium Risk"

    driver_text = " ".join(top_drivers).lower()

    driver_text_nospace = driver_text.replace(" ", "")

    if "complain" in driver_text:
        action = "Priority customer-support intervention. Investigate the customer's issue and follow up promptly."
    elif "daysincelastorder" in driver_text_nospace:
        action = "Launch a personalized re-engagement campaign with relevant products or offers."
    elif "tenure" in driver_text:
        action = "Consider a loyalty-focused retention offer to strengthen long-term engagement."
    elif "satisfactionscore" in driver_text_nospace:
        action = "Prioritize customer experience improvement and follow up on potential service dissatisfaction."
    elif "cashbackamount" in driver_text_nospace:
        action = "Consider a targeted cashback or incentive offer to encourage the next purchase."
    else:
        action = "Target the customer with a personalized retention campaign based on their behavioral profile."

    return risk_status, top_drivers, action


# 4. Predict Button Logic inside Right Column
with right_col:
    if predict_clicked:
        try:
            # Preprocess input data
            X_trans = preprocessor.transform(input_df)

            # Predict Probability
            prob = model.predict_proba(X_trans)[:, 1][0]

            # Calculate SHAP values (explainer now cached, see load_explainer)
            shap_values = explainer(X_trans)
            cust_shap = shap_values.values[0]

            # Extract actual clean feature names from preprocessor
            raw_feature_names = preprocessor.get_feature_names_out()
            cleaned_names = [clean_feature_name(f) for f in raw_feature_names]

            # Create a custom container object to hold clean feature names and shap values for plotting
            class CleanShapObj:
                def __init__(self, values, feature_names):
                    self.values = values
                    self.feature_names = feature_names

            clean_shap_obj = CleanShapObj(cust_shap, cleaned_names)

            # Generate Action & Risk
            risk_status, top_drivers, action = generate_retention_action(
                prob, cust_shap, raw_feature_names
            )

            # Render Results via UI Component
            render_results(risk_status, prob, top_drivers, action, clean_shap_obj)

        except Exception as e:
            st.error(f"Error during prediction or data processing: {e}")
    else:
        st.info(
            "Please fill out the customer details on the left and click **'Predict Churn Risk →'** to see the analysis."
        )
