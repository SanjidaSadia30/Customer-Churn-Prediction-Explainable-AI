import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


def render_main_inputs():
    st.markdown(
        """
        <style>
        input[type="text"], input[type="number"], .stSlider, div[data-baseweb="select"] {
            cursor: default !important;
        }
        div.stButton > button:first-child {
            background-color: #000000;
            color: #ffffff;
            border: 2px solid #000000;
            font-weight: bold;
            border-radius: 6px;
            cursor: pointer !important;
        }
        div.stButton > button:first-child:hover {
            background-color: #333333;
            color: #ffffff;
            border: 2px solid #333333;
        }
        </style>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<p style='font-size: 16px; font-weight: bold; margin-bottom: 12px;'>Customer Input Fields</p>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        preferred_login_device = st.selectbox(
            "Login Device", ["Mobile Phone", "Computer"], index=0
        )
        tenure = st.number_input(
            "Tenure (Months)", min_value=0, value=0, step=1, format="%d"
        )
        warehouse_to_home = st.number_input(
            "Warehouse To Home", min_value=0, value=0, step=1, format="%d"
        )
        city_tier = st.selectbox("City Tier", [1, 2, 3])

        preferred_payment_mode = st.selectbox(
            "Payment Mode",
            ["Debit Card", "Credit Card", "E wallet", "UPI", "Cash on Delivery"],
        )
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        hour_spend_on_app = st.number_input(
            "Hours on App", min_value=0, value=0, step=1, format="%d"
        )
        number_of_device_registered = st.number_input(
            "Devices Reg.", min_value=1, value=1, step=1, format="%d"
        )

        prefer_order_cat = st.selectbox(
            "Order Category",
            ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"],
        )
        satisfaction_score = st.slider("Satisfaction Score", 1, 5, 3)
        marital_status = st.selectbox("Marital Status", ["Single", "Married"])

    with col3:
        number_of_address = st.number_input(
            "Addresses", min_value=1, value=1, step=1, format="%d"
        )
        complain = st.selectbox("Complain (0/1)", [0, 1])
        order_amount_hike_from_last_year = st.number_input(
            "Amount Hike", min_value=0.0, value=0.0, step=0.5
        )
        coupon_used = st.number_input(
            "Coupons Used", min_value=0, value=0, step=1, format="%d"
        )
        order_count = st.number_input(
            "Order Count", min_value=0, value=0, step=1, format="%d"
        )
        day_since_last_order = st.number_input(
            "Days Since Last Order", min_value=0, value=0, step=1, format="%d"
        )
        cashback_amount = st.number_input(
            "Cashback", min_value=0.0, value=0.0, step=0.1
        )

    input_data = {
        "PreferredLoginDevice": [preferred_login_device],
        "Tenure": [float(tenure)],
        "WarehouseToHome": [float(warehouse_to_home)],
        "CityTier": [city_tier],
        "PreferredPaymentMode": [preferred_payment_mode],
        "Gender": [gender],
        "HourSpendOnApp": [float(hour_spend_on_app)],
        "NumberOfDeviceRegistered": [int(number_of_device_registered)],
        "PreferedOrderCat": [prefer_order_cat],
        "SatisfactionScore": [satisfaction_score],
        "MaritalStatus": [marital_status],
        "NumberOfAddress": [int(number_of_address)],
        "Complain": [complain],
        "OrderAmountHikeFromlastYear": [order_amount_hike_from_last_year],
        "CouponUsed": [float(coupon_used)],
        "OrderCount": [float(order_count)],
        "DaySinceLastOrder": [float(day_since_last_order)],
        "CashbackAmount": [cashback_amount],
    }

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("Predict Churn Risk →", use_container_width=True)

    return pd.DataFrame(input_data), predict_clicked


def render_results(risk_status, prob, top_drivers, action, clean_shap_obj):
    st.markdown(
        "<p style='font-size: 15px; font-weight: bold; margin-bottom: 12px;'>Churn Analysis & Action Engine</p>",
        unsafe_allow_html=True,
    )

    box1, arrow1, box2, arrow2, box3 = st.columns([2.5, 0.4, 2.8, 0.4, 3.2])

    with box1:
        bg_color = (
            "#ffebee"
            if risk_status == "High Risk"
            else ("#fff8e1" if risk_status == "Medium Risk" else "#e8f5e9")
        )
        border_color = (
            "#c62828"
            if risk_status == "High Risk"
            else ("#fbc02d" if risk_status == "Medium Risk" else "#2e7d32")
        )

        st.markdown(
            f"""
            <div style="padding: 12px; background-color: {bg_color}; border-left: 4px solid {border_color}; border-radius: 4px; min-height: 130px;">
                <p style="margin: 0; font-size: 11px; font-weight: bold; color: #555;">PROBABILITY</p>
                <h2 style="color: {border_color}; font-size: 28px; margin: 4px 0;">{prob:.1%}</h2>
                <p style="margin: 0; font-weight: bold; font-size: 13px; color: #333;">{risk_status}</p>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with arrow1:
        st.markdown(
            "<div style='text-align: center; font-size: 20px; margin-top: 45px;'>➔</div>",
            unsafe_allow_html=True,
        )

    with box2:
        drivers_text = (
            ", ".join(top_drivers) if top_drivers else "No major risk drivers"
        )
        st.markdown(
            f"""
            <div style="padding: 12px; background-color: #ffffff; border-left: 4px solid #475569; border-radius: 4px; min-height: 130px;">
                <p style="margin: 0; font-size: 11px; font-weight: bold; color: #475569;">TOP REASON</p>
                <p style="margin: 6px 0 0 0; font-size: 12px; font-weight: 600; color: #0f172a;">{drivers_text}</p>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with arrow2:
        st.markdown(
            "<div style='text-align: center; font-size: 20px; margin-top: 45px;'>➔</div>",
            unsafe_allow_html=True,
        )

    with box3:
        st.markdown(
            f"""
            <div style="padding: 12px; background-color: #ffffff; border-left: 4px solid #2563eb; border-radius: 4px; min-height: 130px;">
                <p style="margin: 0; font-size: 11px; font-weight: bold; color: #2563eb;">RECOMMENDED ACTION</p>
                <p style="margin: 6px 0 0 0; font-size: 11.5px; color: #1e293b;">{action}</p>
            </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        "<p style='font-size: 15px; font-weight: bold; margin-bottom: 8px;'>Explainable AI: Feature Impact Analysis</p>",
        unsafe_allow_html=True,
    )

    # Custom Clean Bar Chart guaranteeing 100% actual column names
    fig, ax = plt.subplots(figsize=(5.5, 3.0))

    shap_vals = clean_shap_obj.values
    feat_names = clean_shap_obj.feature_names

    sorted_indices = sorted(
        range(len(shap_vals)), key=lambda k: abs(shap_vals[k]), reverse=True
    )[:6]
    top_feats = [feat_names[i] for i in sorted_indices]
    top_vals = [shap_vals[i] for i in sorted_indices]

    top_feats.reverse()
    top_vals.reverse()

    colors = ["#ef4444" if v > 0 else "#3b82f6" for v in top_vals]
    ax.barh(top_feats, top_vals, color=colors)
    ax.axvline(0, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_title("Top Features Impacting Churn Risk", fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="both", labelsize=8)
    plt.tight_layout()
    st.pyplot(fig)
