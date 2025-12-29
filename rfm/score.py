import pandas as pd
import os
from sqlalchemy import create_engine

# Connexion PostgreSQL
engine = create_engine("postgresql://postgres:123456@localhost:5432/olist_dw")

# Récupérer les données RFM
query = """
WITH rfm AS (
    SELECT
        customer_unique_id,
        order_purchase_timestamp::date AS order_date,
        total_price,
        order_id
    FROM fact_orders
),
rfm_calc AS (
    SELECT
        customer_unique_id,
        MAX(order_date) AS last_purchase,
        COUNT(order_id) AS frequency,
        SUM(total_price) AS monetary
    FROM rfm
    GROUP BY customer_unique_id
)
SELECT
    customer_unique_id,
    CURRENT_DATE - last_purchase AS recency_days,
    frequency,
    monetary
FROM rfm_calc;
"""

# Charger toutes les données depuis PostgreSQL
rfm_df = pd.read_sql(query, engine)

# Calcul des scores R, F, M
rfm_df['R_score'] = pd.qcut(rfm_df['recency_days'], 5, labels=[5,4,3,2,1]).astype(int)
rfm_df['F_score'] = pd.qcut(rfm_df['frequency'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
rfm_df['M_score'] = pd.qcut(rfm_df['monetary'], 5, labels=[1,2,3,4,5]).astype(int)

# Sauvegarder le fichier CSV complet
os.makedirs("D:/s9/bi/OLIST_DW_ML_PROJECT/data/processed", exist_ok=True)
rfm_df.to_csv("D:/s9/bi/OLIST_DW_ML_PROJECT/data/processed/rfm_scores.csv", index=False)

print(f"Fichier rfm_scores.csv créé avec {len(rfm_df)} clients !")
