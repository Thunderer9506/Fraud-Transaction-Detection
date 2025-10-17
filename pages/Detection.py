import streamlit as st
import pandas as pd
import pickle
import json
import io
import os
import matplotlib.pyplot as plt
import seaborn as sns


st.set_page_config(
    page_title="Fraud Transaction Detection",
    page_icon="🔮",
    layout='wide'
)

@st.cache_data
def load_models():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("evaluation.pkl", "rb") as f:
        evaluation = pickle.load(f)
    if model and evaluation:
        return model, evaluation


model,evaluation = load_models()

# Page layout
st.title("🔮 Fraud Transaction Detection")
st.markdown("Use the controls to create a transaction sample and get a fraud prediction.")

st.sidebar.success("1. Select your features\n2. Click 'Predict'")
st.sidebar.divider()
st.sidebar.header("Your Selections:")

# Inputs area
col_inputs, col_output = st.columns([1.2, 1])

with col_inputs:
    st.subheader("Transaction Features")
    customerId = st.number_input('CUSTOMER_ID', 0, 999999, 1364, 1)
    terminalId = st.number_input('TERMINAL_ID', 0, 999999, 7166, 1)
    amt = st.number_input('TX_AMOUNT', 0.0, 1e9, 77.72, 0.01, format="%.2f")
    timeSec = st.number_input('TX_TIME_SECONDS', 0, 10**8, 8187865, 1)
    timeDays = st.number_input('TX_TIME_DAYS', 0, 10000, 94, 1)
    fraudScenario = st.number_input('TX_FRAUD_SCENARIO', 0, 99, 0, 1)
    timeMonth = st.number_input('TX_TIME_MONTH', 1, 12, 7, 1)

    sample = {
        'CUSTOMER_ID': int(customerId),
        'TERMINAL_ID': int(terminalId),
        'TX_AMOUNT': float(amt),
        'TX_TIME_SECONDS': int(timeSec),
        'TX_TIME_DAYS': int(timeDays),
        'TX_FRAUD_SCENARIO': int(fraudScenario),
        'TX_TIME_MONTH': int(timeMonth),
    }

for label, value in sample.items():
    st.sidebar.write(f"**{label}:** {value}")

with col_output:
    st.subheader("Prediction")
    if model is None:
        st.error("Model not found. Place model.pkl in workspace root.")
    else:
        if st.button("Predict 🔮", use_container_width=True):
            try:
                df_input = pd.DataFrame([sample])
                # prediction
                pred = model.predict(df_input)
                pred_label = int(pred[0])
                # probability if available
                prob = None
                if hasattr(model, "predict_proba"):
                    try:
                        prob = model.predict_proba(df_input)[0].max()
                    except Exception:
                        prob = None

                st.metric("Fraud Transaction", ["No Fraud Transaction", "Fraud Transaction"][pred_label])
                if prob is not None:
                    st.write(f"Confidence: {prob:.2%}")

            except Exception as e:
                st.error(f"Prediction failed: {e}")
        else:
            st.write("Click Predict to run the model on the sample transaction.")

        if evaluation:
            with st.expander("Model Evaluation Metrics", expanded=True):
                # display scalar metrics if present
                scalars = {k: v for k, v in evaluation.items() if k != "Confusion Matrix"}
                if scalars:
                    cols = st.columns(len(scalars))
                    for (k, v), c in zip(scalars.items(), cols):
                        try:
                            c.metric(k.replace("_"," ").title(), f"{v:.2f}" if isinstance(v, float) else str(v))
                        except Exception:
                            c.write(f"**{k}**: {v}")

                # confusion matrix if present
                cm = evaluation.get("Confusion Matrix")
                if cm is not None:
                    try:
                        cm_arr = pd.DataFrame(cm)
                        st.write("Confusion Matrix")
                        fig, ax = plt.subplots(figsize=(4,3))
                        sns.heatmap(cm_arr, annot=True, fmt="g", cmap="Blues", ax=ax)
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Actual")
                        st.pyplot(fig)
                    except Exception:
                        st.write(cm)
        else:
            st.info("No evaluation file found. Hence, We cant show you Metrics of the model")