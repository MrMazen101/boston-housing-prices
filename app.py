import pandas as pd
import streamlit as st

from model import complexity_curve, load_data, prediction_trials, train

FIELDS = {
    "RM": "Average number of rooms",
    "LSTAT": "Neighbourhood poverty level (%)",
    "PTRATIO": "Students per teacher",
}

st.set_page_config(page_title="Boston Housing Prices", page_icon="🏡", layout="wide")


@st.cache_resource
def get_model():
    features, prices = load_data()
    return train(features, prices), features, prices


@st.cache_data
def get_curve():
    return complexity_curve(*load_data())


model, features, prices = get_model()
st.title("Boston Housing Prices")
st.write("Estimates a home's price from three facts about it and its neighbourhood.")

# The sliders stop at the data's own limits: a tree cannot predict beyond what it has seen
home = pd.DataFrame([{
    column: st.sidebar.slider(label, float(features[column].min()), float(features[column].max()),
                              float(features[column].median()))
    for column, label in FIELDS.items()
}])
st.metric("Estimated price", f"${model.predict(home)[0]:,.0f}")

left, right = st.columns(2)
with left:
    st.subheader("How deep should the tree be?")
    st.line_chart(get_curve(), y_label="R2 score")
    st.caption("Training keeps improving with depth. Validation stops improving, which is overfitting.")
with right:
    st.subheader("How stable is this estimate?")
    trials = prediction_trials(features, prices, home, model.max_depth)
    st.metric("Range over 10 random training sets", f"${trials.max() - trials.min():,.0f}")
    st.dataframe(pd.DataFrame({"Trial": range(1, 11), "Price": [f"${p:,.0f}" for p in trials]}), hide_index=True)

st.caption("Educational project on 1970s data. Do not use it to value a real home.")
