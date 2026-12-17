# Streamlit app: score a new banking complaint with the saved model
# run from the main project folder with: streamlit run app/streamlit_app.py

import os
import pickle
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(__file__)

# load the trained pipeline and the drop down choices saved at the end of 02_Modeling.ipynb
with open(os.path.join(APP_DIR, "refund_model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(APP_DIR, "choices.pkl"), "rb") as f:
    choices = pickle.load(f)

st.header("Will this complaint end with money back?")
st.write("Enter what we know on the day a banking complaint arrives. The model estimates the chance that the company will close it with monetary relief.")

# each input only offers choices seen in the training data
product = st.selectbox("Product", choices["product"])
sub_product = st.selectbox("Sub product", choices["sub_product_by_product"][product])
issue = st.selectbox("Issue", choices["issues_by_product"][product])
sub_issue = st.selectbox("Sub issue", choices["sub_issue_by_issue"].get(issue, ["Not given"]))
company = st.selectbox("Company", choices["company"])
state = st.selectbox("State", choices["state"])
channel = st.selectbox("How was it sent?", choices["submitted_via"])
older = st.checkbox("Customer is an older American")
service = st.checkbox("Customer is a servicemember")
received = st.date_input("Date received")

# one row with the same columns the model was trained on
complaint = pd.DataFrame([{"product": product, "sub_product": sub_product, "issue": issue, "sub_issue": sub_issue, "company": company, "state": state, "submitted_via": channel, "month": str(received.month), "weekday": received.strftime("%A"), "older_american": int(older), "servicemember": int(service), "zip_hidden": 0}])

probability = model.predict_proba(complaint)[0, 1]
st.subheader(f"Chance of money back: {probability:.0%}")

# the cutoff for the top 20% of 2024 complaints is stored next to the model
cutoff = choices.get("top20_threshold")
if cutoff is not None and probability >= cutoff:
    st.write("This complaint is in the top 20% of scores, so the team should review it first.")
elif cutoff is not None:
    st.write("This complaint is below the top 20% cutoff.")
st.caption("The average banking complaint from 2020 to 2025 had about a 13% chance of money back.")
