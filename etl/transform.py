import pandas as pd
from pathlib import Path

# -----------------------------
# Dossiers de données
# -----------------------------
RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Chargement des CSV
# -----------------------------
customers = pd.read_csv(RAW_DATA_DIR / "olist_customers_dataset.csv")
orders = pd.read_csv(RAW_DATA_DIR / "olist_orders_dataset.csv")
order_items = pd.read_csv(RAW_DATA_DIR / "olist_order_items_dataset.csv")
payments = pd.read_csv(RAW_DATA_DIR / "olist_order_payments_dataset.csv")
products = pd.read_csv(RAW_DATA_DIR / "olist_products_dataset.csv")
sellers = pd.read_csv(RAW_DATA_DIR / "olist_sellers_dataset.csv")
category = pd.read_csv(RAW_DATA_DIR / "product_category_name_translation.csv")

# -----------------------------
# Créer DIMENSIONS
# -----------------------------

# DIM Customers
dim_customers = customers[[
    "customer_unique_id",
    "customer_city",
    "customer_state"
]].drop_duplicates()
dim_customers.to_csv(PROCESSED_DIR / "dim_customers.csv", index=False)

# DIM Sellers
dim_sellers = sellers[[
    "seller_id",
    "seller_city",
    "seller_state"
]].drop_duplicates()
dim_sellers.to_csv(PROCESSED_DIR / "dim_sellers.csv", index=False)

# DIM Products (avec traduction catégorie)
dim_products = products.merge(
    category,
    left_on="product_category_name",
    right_on="product_category_name",
    how="left"
)
dim_products = dim_products[[
    "product_id",
    "product_category_name_english"
]].drop_duplicates()
dim_products.to_csv(PROCESSED_DIR / "dim_products.csv", index=False)

# DIM Payments
dim_payments = payments[[
    "order_id",
    "payment_type",
    "payment_installments",
    "payment_value"
]]
dim_payments.to_csv(PROCESSED_DIR / "dim_payments.csv", index=False)

# DIM Date (à partir des dates de commandes)
orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"])
dim_date = pd.DataFrame()
dim_date["order_purchase_timestamp"] = orders["order_purchase_timestamp"].drop_duplicates()
dim_date["day"]     = dim_date["order_purchase_timestamp"].dt.day
dim_date["month"]   = dim_date["order_purchase_timestamp"].dt.month
dim_date["year"]    = dim_date["order_purchase_timestamp"].dt.year
dim_date["quarter"] = dim_date["order_purchase_timestamp"].dt.quarter
dim_date.to_csv(PROCESSED_DIR / "dim_date.csv", index=False)

# -----------------------------
# TABLE DE FAITS (Fact Orders)
# -----------------------------
# garder uniquement les commandes livrées
orders_delivered = orders[orders["order_status"] == "delivered"]

# Merge clients
fact_orders = orders_delivered.merge(
    customers,
    on="customer_id",
    how="left"
)

# Merge order items pour avoir product_id + seller_id + price + freight
fact_orders = fact_orders.merge(
    order_items,
    on="order_id",
    how="left"
)

# Merge paiements
fact_orders = fact_orders.merge(
    payments,
    on="order_id",
    how="left"
)

# Calcul du montant total (prix produit + frais)
fact_orders["total_price"] = fact_orders["price"] + fact_orders["freight_value"]

# Sélection des colonnes finales
fact_orders = fact_orders[[
    "order_id",
    "customer_unique_id",
    "order_purchase_timestamp",
    "payment_type",
    "payment_installments",
    "total_price",
    "product_id",
    "seller_id"
]]

fact_orders.to_csv(PROCESSED_DIR / "fact_orders.csv", index=False)

print("✅ ETL terminé. Dimensions et fact_orders générés !")
