# Olist Data Warehouse & ML Project

Projet d'analyse e-commerce basé sur le dataset **Olist Brazilian E-commerce**.

## Architecture

- **ETL** : Python (pandas, SQLAlchemy)
- **Data Warehouse** : PostgreSQL (schéma étoile simplifié)
- **Machine Learning** : segmentation clients (K-Means)
- **Visualisation** : Power BI / notebooks Jupyter

## Structure du projet

- `data/raw/` : données brutes Kaggle (CSV)
- `data/processed/` : données nettoyées / tables de faits et dimensions
- `etl/` : scripts `extract.py`, `transform.py`, `load.py`
- `warehouse/` : `schema.sql` (schéma du Data Warehouse)
- `ml/` : `customer_segmentation.py`
- `notebooks/` : notebooks d'exploration et d'analyse
- `dashboards/` : rapports Power BI

## Pipeline

1. **Extract** : lecture des CSV Olist
2. **Transform** : création d'une table de faits `fact_orders`
3. **Load** : chargement dans PostgreSQL (`olist_dw.fact_orders`)
4. **ML** : clustering des clients par montant total dépensé
5. **Viz** : construction de dashboards sur les segments de clients

## Commandes principales

Dans un terminal (après activation de l'environnement virtuel) :

```bash
python etl/extract.py
python etl/transform.py
python etl/load.py
python ml/customer_segmentation.py
```

## Concepts clés

- **Table de faits** : `fact_orders` (ventes / commandes)
- **Dimensions** : `dim_customer` (client), temps, produit (à enrichir)

Ce projet illustre une chaîne complète : **ETL → Data Warehouse → Machine Learning → Visualisation**.
