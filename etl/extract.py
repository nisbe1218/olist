import pandas as pd
from pathlib import Path

RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
ARCHIVE_DIR = Path(__file__).resolve().parents[2] / "archive"

# Préférence : lire dans data/raw ; sinon fallback vers archive
CUSTOMERS_PATHS = [
    RAW_DATA_DIR / "olist_customers_dataset.csv",
    ARCHIVE_DIR / "olist_customers_dataset.csv",
]
ORDERS_PATHS = [
    RAW_DATA_DIR / "olist_orders_dataset.csv",
    ARCHIVE_DIR / "olist_orders_dataset.csv",
]
PAYMENTS_PATHS = [
    RAW_DATA_DIR / "olist_order_payments_dataset.csv",
    ARCHIVE_DIR / "olist_order_payments_dataset.csv",
]


def _read_first_existing(paths):
    for p in paths:
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(f"Aucun des chemins suivants n'existe : {paths}")


if __name__ == "__main__":
    customers = _read_first_existing(CUSTOMERS_PATHS)
    orders = _read_first_existing(ORDERS_PATHS)
    payments = _read_first_existing(PAYMENTS_PATHS)

    print("Customers:")
    print(customers.head())
    print("\nOrders:")
    print(orders.head())
    print("\nPayments:")
    print(payments.head())
