import pandas as pd

def create_input_df(gender, senior, tenure, monthly, total, contract, payment):

    contract_map = {
        "Month-to-month": 0,
        "One year": 1,
        "Two year": 2
    }

    payment_map = {
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer": 2,
        "Credit card": 3
    }

    df = pd.DataFrame({
        "gender": [1 if gender == "Male" else 0],
        "SeniorCitizen": [senior],
        "tenure": [tenure],
        "MonthlyCharges": [monthly],
        "TotalCharges": [total],
        "Contract": [contract_map[contract]],
        "PaymentMethod": [payment_map[payment]]
    })

    return df