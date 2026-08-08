# ==========================================================
# Import Libraries
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================================
# Streamlit Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Life Expectancy Prediction",
    page_icon="🏥",
    layout="wide"
)

# ==========================================================
# Custom Styling (Predict Button)
# ==========================================================

st.markdown(
    """
    <style>
    div[data-testid="stFormSubmitButton"] button {
        background-color: #1a8a72;
        color: white;
        border: none;
        font-weight: 600;
        transition: background-color 0.2s ease-in-out;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #146356;
        color: white;
        border: none;
    }
    div[data-testid="stFormSubmitButton"] button:active {
        background-color: #0f3d3e;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# Load Saved Model & Preprocessing Objects
# ==========================================================

model = joblib.load("models/life_expectancy_model.pkl")
imputer = joblib.load("models/Life Expectancy Imputer.pkl")
pt = joblib.load("models/Life Expectancy PowerTransformer.pkl")

# ==========================================================
# Banner Image
# ==========================================================

st.image("assets/banner.png", use_container_width=True)

# ==========================================================
# Application Title
# ==========================================================
st.markdown("""
# 🏥 Life Expectancy Prediction

Predict the life expectancy of a country using
Machine Learning based on health, economic and demographic indicators.
""")

st.info(
    "📌 Fill in the details below and click **Predict Life Expectancy**."
)

st.divider()

# ==========================================================
# Prediction Form
# ==========================================================

with st.form("prediction_form"): 

        st.subheader("📝 Enter Feature Values")

        col1, col2 = st.columns(2)

    # ---------------- LEFT COLUMN ---------------- #

        with col1:

            st.markdown("#### 🌍 General Information")
            year = st.slider(
            "Year",
            min_value=2000,
            max_value=2035,
            value=2015
        )

            status = st.selectbox(
            "Status",
            ["Developing", "Developed"]
        )

            st.markdown("#### ❤️ Health Indicators")
            adult_mortality = st.slider(
            "Adult Mortality",
            0,
            800,
            200
        )

            infant_deaths = st.slider(
            "Infant Deaths",
            0,
            200,
            10
        )

            alcohol = st.slider(
            "Alcohol Consumption",
            0.0,
            20.0,
            5.0
        )

            percentage_expenditure = st.number_input(
            "Percentage Expenditure",
            min_value=0.0,
            value=100.0
        )

            hepatitis_b = st.slider(
            "Hepatitis B Immunization (%)",
            0,
            100,
            85
        )

            measles = st.number_input(
            "Measles Cases",
            min_value=0,
            value=100
        )

            bmi = st.slider(
            "BMI",
            10.0,
            60.0,
            25.0
        )

            under_five_deaths = st.slider(
            "Under-Five Deaths",
            0,
            300,
            20
        )

    # ---------------- RIGHT COLUMN ---------------- #

        with col2:

            polio = st.slider(
            "Polio Immunization (%)",
            0,
            100,
            85
        )

            total_expenditure = st.slider(
            "Total Expenditure",
            0.0,
            20.0,
            6.0
        )

            diphtheria = st.slider(
            "Diphtheria Immunization (%)",
            0,
            100,
            85
        )

            hiv_aids = st.slider(
            "HIV/AIDS",
            0.0,
            50.0,
            1.0
        )
            st.markdown("### 💰 Economic Indicators")
            gdp = st.number_input(
            "GDP",
            min_value=0.0,
            value=5000.0
        )

            population = st.number_input(
            "Population",
            min_value=0.0,
            value=1000000.0,
            step=1000.0,
            format="%.0f"
        )

            thinness_1_19 = st.slider(
            "Thinness (1-19 Years)",
            0.0,
            30.0,
            5.0
        )

            thinness_5_9 = st.slider(
            "Thinness (5-9 Years)",
            0.0,
            30.0,
            5.0
        )

            income_composition = st.slider(
            "Income Composition of Resources",
            0.0,
            1.0,
            0.65
        )

            st.markdown("### 🎓 Education")
            schooling = st.slider(
            "Schooling (Years)",
            0.0,
            25.0,
            12.0
        )

        st.markdown("---")

        predict = st.form_submit_button(
            "🚀 Predict Life Expectancy",
            use_container_width=True
    )

    # ==========================================================
# Prediction Logic
# ==========================================================

if predict:

    # Convert Status to numeric
    if status == "Developing":
        status = 0
    else:
        status = 1

    # Create DataFrame in the exact order used during training
    input_df = pd.DataFrame({

        'Year': [year],
        'Status': [status],
        'Adult Mortality': [adult_mortality],
        'Infant Deaths': [infant_deaths],
        'Alcohol': [alcohol],
        'Percentage Expenditure': [percentage_expenditure],
        'Hepatitis B': [hepatitis_b],
        'Measles': [measles],
        'Bmi': [bmi],
        'Under-Five Deaths': [under_five_deaths],
        'Polio': [polio],
        'Total Expenditure': [total_expenditure],
        'Diphtheria': [diphtheria],
        'Hiv/Aids': [hiv_aids],
        'Gdp': [gdp],
        'Population': [population],
        'Thinness  1-19 Years': [thinness_1_19],
        'Thinness 5-9 Years': [thinness_5_9],
        'Income Composition Of Resources': [income_composition],
        'Schooling': [schooling]

    })

    # ----------------------------------------------------
    # Missing Value Imputation
    # ----------------------------------------------------

    input_df = pd.DataFrame(
        imputer.transform(input_df),
        columns=input_df.columns
    )

    # ----------------------------------------------------
    # Power Transformation
    # (pt was fit ONLY on these 7 skewed columns during
    # training, so it must only be applied to these 7 here)
    # ----------------------------------------------------

    cols_to_transform = [
        'Population',
        'Infant Deaths',
        'Under-Five Deaths',
        'Measles',
        'Hiv/Aids',
        'Percentage Expenditure',
        'Gdp'
    ]

    input_df[cols_to_transform] = pt.transform(input_df[cols_to_transform])

    # ----------------------------------------------------
    # Prediction
    # ----------------------------------------------------

    prediction = model.predict(input_df)[0]

    st.success("Prediction Completed Successfully!")

    col1, col2 = st.columns([1,1])

    with col1:
      st.metric(
        label="Predicted Life Expectancy",
        value=f"{prediction:.2f} Years"
    )

    with col2:

        if prediction < 55:
            st.error("Life Expectancy Level : Low")

        elif prediction < 70:
         st.warning("Life Expectancy Level : Average")

        elif prediction < 80:
            st.success("Life Expectancy Level : Good")

        else:
            st.success("Life Expectancy Level : Excellent")

    st.divider()

    st.subheader("📊 Prediction Summary")

    summary = pd.DataFrame({

            "Feature":[
            "Year",
            "Status",
            "Adult Mortality",
            "Infant Deaths",
            "Alcohol",
            "Percentage Expenditure",
            "Hepatitis B",
            "Measles",
            "BMI",
            "Under Five Deaths",
            "Polio",
            "Total Expenditure",
            "Diphtheria",
            "HIV/AIDS",
            "GDP",
            "Population",
            "Thinness 1-19 Years",
            "Thinness 5-9 Years",
            "Income Composition",
            "Schooling"
            ],

            "Value":[
            year,
            "Developing" if status==0 else "Developed",
            adult_mortality,
            infant_deaths,
            alcohol,
            percentage_expenditure,
            hepatitis_b,
            measles,
            bmi,
            under_five_deaths,
            polio,
            total_expenditure,
            diphtheria,
            hiv_aids,
            gdp,
            population,
            thinness_1_19,
            thinness_5_9,
            income_composition,
            schooling
            ]

})

    st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
            )

    st.divider()

with st.expander("🤖 Model Information"):

    st.write("""
    **Model Used**

    ✅ Random Forest Regressor

    **Preprocessing**

    • Missing Value Imputation

    • Power Transformation

    **Target Variable**

    • Life Expectancy

    **Features Used**

    • 20 Features

    **Deployment**

    • Streamlit
    """)

    st.markdown("---")

st.caption(
    "Life Expectancy Prediction using Machine Learning"
)