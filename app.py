import pandas as pd
import streamlit as st
import joblib


# Load trained model
model = joblib.load("../outputs/model/churn_model.pkl")


st.title("Customer Churn Prediction")


tenure = st.number_input(
    "Customer Tenure",
    min_value=0,
    max_value=100
)


totalcharges = st.number_input(
    "Total Charges",
    min_value=0.0
)


contract = st.selectbox(
    "Contract Type",
    [
        "Month-to-month",
        "One year",
        "Two year"
    ]
)


fiber = st.selectbox(
    "Internet Service Fiber Optic",
    ["No", "Yes"]
)


payment = st.selectbox(
    "Electronic Check Payment",
    ["No", "Yes"]
)


support = st.selectbox(
    "Tech Support Available",
    ["No", "Yes"]
)


paperless = st.selectbox(
    "Paperless Billing",
    ["No", "Yes"]
)



if st.button("Predict Churn"):

# Create dataframe with ALL model features
    input_data = pd.DataFrame(
        columns=model.feature_names_in_
    )


# Create one empty row
    input_data.loc[0] = 0


# Put user selected values

    input_data["tenure"] = tenure

    input_data["TotalCharges"] = totalcharges


    input_data["Contract_One year"] = (
        1 if contract == "One year" else 0
    )


    input_data["Contract_Two year"] = (
        1 if contract == "Two year" else 0
    )


    input_data["InternetService_Fiber optic"] = (
        1 if fiber == "Yes" else 0
    )


    input_data["PaymentMethod_Electronic check"] = (
        1 if payment == "Yes" else 0
    )


    input_data["TechSupport_Yes"] = (
        1 if support == "Yes" else 0
    )


    input_data["PaperlessBilling"] = (
        1 if paperless == "Yes" else 0
    )



# Prediction

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)[0][1]



    if prediction[0] == 1:

        st.error(
            "Customer is likely to churn"
        )

    else:

        st.success(
            "Customer is likely to stay"
        )



    st.write(
        "Churn Probability:",
        round(probability*100,2),
        "%"
    )
