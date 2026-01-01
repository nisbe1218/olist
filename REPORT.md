# Rapport du projet — Olist Data Warehouse & ML

## 1. Contexte et objectif
Ce projet vise à construire une chaîne d'analyse e‑commerce complète : ingestion des données brutes, transformation et modélisation dans un entrepôt de données (Data Warehouse), application de méthodes de segmentation client (RFM + K‑Means) et production de livrables pour la visualisation (dashboards / notebooks).

## 2. Architecture technique
- Langage principal : Python (pandas, SQLAlchemy)
- Entrepôt : PostgreSQL (schéma en étoile, fichier `warehouse/schema.sql`)
- Orchestration : scripts Python (ETL) — automatisation future recommandée via Airflow
- Machine Learning : segmentation RFM + K‑Means (notebook dans `ml/`)
- Visualisation : Power BI / notebooks / `dashboards/`

## 3. Données et artefacts
- Sources brutes : dossier `data/raw/` (CSV fournis par Olist)
- Produits traités : `data/processed/` contient les tables transformées, ex. :
  - `fact_orders.csv` — table de faits des commandes
  - `dim_customers.csv` — dimension clients
  - `dim_products.csv`, `dim_sellers.csv`, `dim_date.csv` — dimensions auxiliaires
  - `rfm_scores.csv`, `rfm_clusters_final.csv` — résultats de la segmentation

## 4. Pipeline ETL
- Extraction : `etl/extract.py` lit les CSV bruts
- Transformation : `etl/transform.py` nettoie et génère `fact_orders` et dimensions
- Chargement : `etl/load.py` écrit dans PostgreSQL selon le schéma de `warehouse/schema.sql`

Commandes d'exécution (après activation de l'environnement Python) :

```bash
python etl/extract.py
python etl/transform.py
python etl/load.py
python ml/customer_segmentation.py  # ou exécuter le notebook
```

## 5. Modélisation & résultats
- Méthode : calcul de scores RFM (Récence, Fréquence, Montant) puis application de K‑Means pour segmenter les clients.
- Sorties : fichiers de scores et clusters importables en base ou en dashboards (`data/processed/`).

## 6. Fichiers et points d'intérêt
- `etl/` : scripts ETL (extract/transform/load)
- `warehouse/schema.sql` : définition du modèle en étoile
- `ml/rfm_kmeans_segmentation.ipynb` : notebook d'expérimentation
- `dashboards/` : rapports Power BI et ressources de visualisation

## 7. Recommandations
1. Ajouter tests de qualité des données et logs dans `etl/` (ex. validations de champs clés, valeurs manquantes, doublons).
2. Automatiser l'exécution avec Airflow ou un job Cron pour assurer périodicité.
3. Versionner les artefacts ML (scores, modèles) et enregistrer les paramètres d'expérimentation (MLflow ou équivalent).
4. Enrichir le schéma DW (ex. données de géolocalisation, catégories produit) et documenter les grains des tables.
5. Publier un rapport PDF/Markdown pour parties prenantes (je peux le générer à partir de ce `REPORT.md`).

## 8. Prochaines étapes proposées
- Générer le PDF du rapport et livrable Markdown.
- Ajouter un DAG Airflow minimal ou un script de cron pour exécuter le pipeline.
- Créer des notebooks d'analyse et des templates de visualisation standardisés pour KPIs (LTV, churn, ARPU).

---

Si vous voulez, je peux maintenant :
- générer un PDF à partir de ce `REPORT.md` (besoin de wkhtmltopdf / pandoc ou extension VS Code),
- créer un DAG Airflow minimal pour automatiser l'ETL,
- ou détailler le schéma des tables avec exemples de colonnes.

Lequel préférez‑vous ?