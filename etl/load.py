from sqlalchemy import create_engine
import pandas as pd
from pathlib import Path

print(">>> LOAD.PY — CHARGEMENT DU DATA WAREHOUSE OLIST <<<")

# 📁 Dossier des CSV transformés
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

# 🐘 Connexion PostgreSQL
DB_URL = "postgresql://postgres:123456@localhost:5432/olist_dw"
engine = create_engine(DB_URL)

# 🧱 Tables à charger (table SQL → fichier CSV)
TABLES = {
    "dim_customers": "dim_customers.csv",
    "dim_date": "dim_date.csv",
    "dim_payments": "dim_payments.csv",
    "dim_products": "dim_products.csv",
    "dim_sellers": "dim_sellers.csv",
    "fact_orders": "fact_orders.csv"
}

for table_name, file_name in TABLES.items():
    path = PROCESSED_DIR / file_name

    print(f"\n📥 Chargement de {file_name}")

    if not path.exists():
        print(f"❌ Fichier introuvable : {path}")
        continue

    df = pd.read_csv(
        path,
        encoding="latin1",
        engine="python"
    )

    print(f"   ✔ {len(df)} lignes lues")

    df.to_sql(
        table_name,
        engine,
        schema="public",
        if_exists="replace",
        index=False,
        method="multi"
    )

    print(f"   ✅ Table {table_name} créée")

engine.dispose()
print("\n🎉 DATA WAREHOUSE CHARGÉ AVEC SUCCÈS")
