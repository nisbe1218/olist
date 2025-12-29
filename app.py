# app.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Charger modèle et scaler
rf_model = joblib.load("rfm/rfm_rf_model.pkl")
scaler = joblib.load("rfm/rfm_scaler.pkl")

# Charger données RFM et calculer les clusters
rfm_df = pd.read_csv("data/processed/rfm_scores.csv")

# Préparer les données pour la prédiction de cluster
features = rfm_df[["R_score", "F_score", "M_score"]]
features_scaled = scaler.transform(features)
rfm_df["Segment"] = rf_model.predict(features_scaled)

st.title("Dashboard Segmentation Clients RFM")

# Afficher résumé des clusters
st.subheader("Résumé des segments")
st.dataframe(
    rfm_df.groupby("Segment")[
        ["R_score", "F_score", "M_score", "customer_unique_id"]
    ].mean()
)

# Scatter plot
st.subheader("Scatter plot R vs M")
fig, ax = plt.subplots()
sns.scatterplot(
    data=rfm_df,
    x="R_score",
    y="M_score",
    hue="Segment",
    palette="Set2",
    ax=ax,
)
st.pyplot(fig)

# Prédiction nouveau client
st.subheader("Prédiction segment nouveau client")
R = st.number_input("R_score", min_value=1, max_value=5)
F = st.number_input("F_score", min_value=1, max_value=5)
M = st.number_input("M_score", min_value=1, max_value=5)

if st.button("Prédire segment"):
    nouveau_client = [[R, F, M]]
    nouveau_scaled = scaler.transform(nouveau_client)
    cluster_pred = rf_model.predict(nouveau_scaled)[0]
    segment_names = {
        0: "Clients VIP",
        1: "Clients à risque",
        2: "Clients fidèles",
        3: "Nouveaux clients",
    }
    st.success(f"Segment prédit : {segment_names.get(cluster_pred, cluster_pred)}")
