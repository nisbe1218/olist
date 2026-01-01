from pathlib import Path
import numpy as np

try:
    import streamlit as st
except ImportError:
    print("Module 'streamlit' non installé. Installez-le avec :\n  pip install streamlit\nou\n  pip install -r requirements.txt\n\nPuis lancez l'application avec :\n  streamlit run ml/strem.py")
    import sys
    sys.exit(1)

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Configuration de la page
st.set_page_config(
    page_title="Olist RFM Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé pour un design moderne
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(120deg, #2E86AB 0%, #A23B72 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
    }
    .segment-card {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background-color: #f0f2f6;
        border-radius: 10px 10px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, #2E86AB 0%, #A23B72 100%);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Déterminer dossier du script et charger pkl depuis ce dossier
HERE = Path(__file__).resolve().parent
model_path = HERE / "rfm_rf_model.pkl"
scaler_path = HERE / "rfm_scaler.pkl"

if not model_path.exists() or not scaler_path.exists():
    st.error(f"⚠️ Fichiers modèles introuvables: {model_path} ou {scaler_path}")
    st.stop()

# Cache pour optimiser les performances
@st.cache_resource
def load_models():
    rf_model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return rf_model, scaler

@st.cache_data
def load_data():
    rfm_csv = Path("data/processed/rfm_scores.csv")
    if not rfm_csv.exists():
        st.error(f"⚠️ Fichier RFM introuvable: {rfm_csv}")
        st.stop()
    return pd.read_csv(rfm_csv)

rf_model, scaler = load_models()
rfm_df = load_data()

# Préparer les données pour la prédiction de cluster
features = rfm_df[["R_score", "F_score", "M_score"]]
features_scaled = scaler.transform(features)
rfm_df["Segment"] = rf_model.predict(features_scaled)

# Mapping des segments
segment_names = {
    0: "🌟 Clients VIP",
    1: "⚠️ Clients à risque",
    2: "💎 Clients fidèles",
    3: "🆕 Nouveaux clients"
}
segment_colors = {
    0: "#FFD700",
    1: "#FF6B6B",
    2: "#4ECDC4",
    3: "#95E1D3"
}

rfm_df["Segment_Label"] = rfm_df["Segment"].map(segment_names)

# Header
st.markdown('<h1 class="main-header">📊 Olist RFM Analytics Dashboard</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar pour filtres
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/combo-chart.png", width=100)
    st.title("🎛️ Filtres & Options")
    
    # Filtre par segment
    selected_segments = st.multiselect(
        "Sélectionner segments",
        options=list(segment_names.values()),
        default=list(segment_names.values())
    )
    
    # Filtre par score
    st.subheader("Filtres RFM")
    r_filter = st.slider("Récence (R_score)", 1, 5, (1, 5))
    f_filter = st.slider("Fréquence (F_score)", 1, 5, (1, 5))
    m_filter = st.slider("Montant (M_score)", 1, 5, (1, 5))
    
    # Options d'affichage
    st.subheader("⚙️ Options")
    show_3d = st.checkbox("Afficher graphique 3D", value=True)
    show_distribution = st.checkbox("Afficher distributions", value=True)

# Filtrer les données
filtered_df = rfm_df[
    (rfm_df["Segment_Label"].isin(selected_segments)) &
    (rfm_df["R_score"].between(r_filter[0], r_filter[1])) &
    (rfm_df["F_score"].between(f_filter[0], f_filter[1])) &
    (rfm_df["M_score"].between(m_filter[0], m_filter[1]))
]

# KPIs en haut
st.subheader("📈 Métriques Clés")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="👥 Total Clients",
        value=f"{len(filtered_df):,}",
        delta=f"{len(filtered_df) - len(rfm_df)} depuis filtre"
    )

with col2:
    avg_r = filtered_df["R_score"].mean()
    st.metric(
        label="⏱️ Récence Moy.",
        value=f"{avg_r:.2f}",
        delta=f"{avg_r - rfm_df['R_score'].mean():.2f}"
    )

with col3:
    avg_f = filtered_df["F_score"].mean()
    st.metric(
        label="🔄 Fréquence Moy.",
        value=f"{avg_f:.2f}",
        delta=f"{avg_f - rfm_df['F_score'].mean():.2f}"
    )

with col4:
    avg_m = filtered_df["M_score"].mean()
    st.metric(
        label="💰 Montant Moy.",
        value=f"{avg_m:.2f}",
        delta=f"{avg_m - rfm_df['M_score'].mean():.2f}"
    )

st.markdown("---")

# Tabs pour organisation
tab1, tab2, tab3, tab4 = st.tabs(["📊 Vue d'ensemble", "🔍 Analyse Détaillée", "🤖 Prédiction", "📥 Export"])

with tab1:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎯 Distribution des Segments")
        
        # Graphique en donut interactif
        segment_counts = filtered_df["Segment_Label"].value_counts().reset_index()
        segment_counts.columns = ["Segment", "Count"]
        
        fig_donut = go.Figure(data=[go.Pie(
            labels=segment_counts["Segment"],
            values=segment_counts["Count"],
            hole=0.5,
            marker=dict(colors=[segment_colors[i] for i in range(len(segment_counts))]),
            textinfo='label+percent',
            textfont_size=14
        )])
        fig_donut.update_layout(
            height=400,
            showlegend=True,
            title_text="Répartition des clients par segment",
            title_x=0.5
        )
        st.plotly_chart(fig_donut, use_container_width=True)
    
    with col2:
        st.subheader("📋 Résumé Segments")
        summary_mean = filtered_df.groupby('Segment_Label')[["R_score", "F_score", "M_score"]].mean()
        summary_count = filtered_df.groupby('Segment_Label')["customer_unique_id"].nunique()
        summary = summary_mean.copy()
        summary["Nb_Clients"] = summary_count
        st.dataframe(
            summary.style.background_gradient(cmap='YlGnBu', subset=["R_score", "F_score", "M_score"]).format("{:.2f}"),
            height=400
        )

    # Scatter plot interactif 2D
    st.subheader("📍 Scatter Plot Interactif: Récence vs Montant")
    fig_scatter = px.scatter(
        filtered_df,
        x='R_score',
        y='M_score',
        color='Segment_Label',
        size='F_score',
        hover_data=['customer_unique_id', 'R_score', 'F_score', 'M_score'],
        color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
        title="Analyse RFM: Récence vs Montant (taille = Fréquence)"
    )
    fig_scatter.update_layout(height=500)
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    if show_3d:
        st.subheader("🌐 Visualisation 3D des Segments")
        fig_3d = px.scatter_3d(
            filtered_df.sample(min(1000, len(filtered_df))),  # Limiter pour performance
            x='R_score',
            y='F_score',
            z='M_score',
            color='Segment_Label',
            color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
            hover_data=['customer_unique_id'],
            title="Espace RFM 3D"
        )
        fig_3d.update_layout(height=600)
        st.plotly_chart(fig_3d, use_container_width=True)
    
    if show_distribution:
        st.subheader("📊 Distributions des Scores par Segment")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig_r = px.box(filtered_df, x='Segment_Label', y='R_score', color='Segment_Label',
                          color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
                          title="Distribution Récence")
            st.plotly_chart(fig_r, use_container_width=True)
        
        with col2:
            fig_f = px.box(filtered_df, x='Segment_Label', y='F_score', color='Segment_Label',
                          color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
                          title="Distribution Fréquence")
            st.plotly_chart(fig_f, use_container_width=True)
        
        with col3:
            fig_m = px.box(filtered_df, x='Segment_Label', y='M_score', color='Segment_Label',
                          color_discrete_map={v: segment_colors[k] for k, v in segment_names.items()},
                          title="Distribution Montant")
            st.plotly_chart(fig_m, use_container_width=True)
    
    # Heatmap de corrélation
    st.subheader("🔥 Heatmap de Corrélation")
    corr_matrix = filtered_df[["R_score", "F_score", "M_score", "Segment"]].corr()
    fig_heatmap = px.imshow(
        corr_matrix,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        title="Matrice de corrélation RFM"
    )
    fig_heatmap.update_layout(height=400)
    st.plotly_chart(fig_heatmap, use_container_width=True)

with tab3:
    st.subheader("🤖 Prédiction de Segment pour Nouveau Client")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 🎯 Entrez les scores RFM")
        
        with st.form("prediction_form"):
            R = st.slider("📅 Récence (R_score)", 1, 5, 3, 
                         help="1 = très récent, 5 = ancien")
            F = st.slider("🔄 Fréquence (F_score)", 1, 5, 3,
                         help="1 = peu fréquent, 5 = très fréquent")
            M = st.slider("💰 Montant (M_score)", 1, 5, 3,
                         help="1 = faible montant, 5 = montant élevé")
            
            submitted = st.form_submit_button("🚀 Prédire le Segment", use_container_width=True)
        
        if submitted:
            nouveau_client = [[R, F, M]]
            nouveau_scaled = scaler.transform(nouveau_client)
            cluster_pred = rf_model.predict(nouveau_scaled)[0]
            proba = rf_model.predict_proba(nouveau_scaled)[0]
            
            segment_label = segment_names[cluster_pred]
            segment_color = segment_colors[cluster_pred]
            
            st.markdown(f"""
            <div style="background-color: {segment_color}; padding: 2rem; border-radius: 15px; text-align: center; margin-top: 1rem;">
                <h2 style="color: white; margin: 0;">Segment Prédit</h2>
                <h1 style="color: white; margin: 0.5rem 0; font-size: 3rem;">{segment_label}</h1>
                <p style="color: white; font-size: 1.2rem;">Confiance: {proba[cluster_pred]*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Afficher les probabilités pour tous les segments
            st.markdown("### 📊 Probabilités par segment")
            prob_df = pd.DataFrame({
                'Segment': [segment_names[i] for i in range(len(proba))],
                'Probabilité': proba
            })
            fig_prob = px.bar(
                prob_df,
                x='Probabilité',
                y='Segment',
                orientation='h',
                color='Probabilité',
                color_continuous_scale='Viridis'
            )
            fig_prob.update_layout(height=300)
            st.plotly_chart(fig_prob, use_container_width=True)
    
    with col2:
        st.markdown("### 💡 Recommandations par Segment")
        
        recommendations = {
            0: {
                "icon": "🌟",
                "title": "Clients VIP",
                "desc": "Vos meilleurs clients !",
                "actions": [
                    "✅ Programme de fidélité exclusif",
                    "✅ Offres personnalisées premium",
                    "✅ Service client prioritaire",
                    "✅ Événements VIP"
                ]
            },
            1: {
                "icon": "⚠️",
                "title": "Clients à risque",
                "desc": "Attention, risque de churn",
                "actions": [
                    "🎁 Offres de réactivation",
                    "📧 Campagne email ciblée",
                    "💬 Enquête de satisfaction",
                    "🎯 Promotions attractives"
                ]
            },
            2: {
                "icon": "💎",
                "title": "Clients fidèles",
                "desc": "Fidèles et réguliers",
                "actions": [
                    "⭐ Programme de parrainage",
                    "🎁 Récompenses de fidélité",
                    "📱 Newsletter exclusive",
                    "🎉 Bonus anniversaire"
                ]
            },
            3: {
                "icon": "🆕",
                "title": "Nouveaux clients",
                "desc": "Bienvenue !",
                "actions": [
                    "👋 Email de bienvenue",
                    "🎁 Offre premier achat",
                    "📚 Guides d'utilisation",
                    "💬 Onboarding personnalisé"
                ]
            }
        }
        
        if submitted:
            rec = recommendations[cluster_pred]
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {segment_color}20 0%, {segment_color}40 100%); 
                        padding: 1.5rem; border-radius: 10px; border-left: 5px solid {segment_color};">
                <h3>{rec['icon']} {rec['title']}</h3>
                <p><em>{rec['desc']}</em></p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("#### 🎯 Actions recommandées:")
            for action in rec['actions']:
                st.markdown(f"- {action}")

with tab4:
    st.subheader("📥 Export des Données")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💾 Télécharger les données filtrées")
        
        # Préparer les données pour export
        export_df = filtered_df[["customer_unique_id", "R_score", "F_score", "M_score", "Segment", "Segment_Label"]]
        
        csv = export_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Télécharger CSV",
            data=csv,
            file_name=f"rfm_segments_export_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        # Export Excel
        try:
            from io import BytesIO
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                export_df.to_excel(writer, index=False, sheet_name='RFM_Segments')
            
            st.download_button(
                label="⬇️ Télécharger Excel",
                data=buffer.getvalue(),
                file_name=f"rfm_segments_export_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.ms-excel",
                use_container_width=True
            )
        except ImportError:
            st.info("📦 Installez 'openpyxl' pour exporter en Excel: pip install openpyxl")
    
    with col2:
        st.markdown("### 📊 Statistiques d'Export")
        st.metric("Nombre de lignes", len(export_df))
        st.metric("Nombre de colonnes", len(export_df.columns))
        st.metric("Segments inclus", len(export_df["Segment"].unique()))
        
        st.info(f"""
        📋 **Résumé:**
        - {len(export_df):,} clients exportés
        - Filtres appliqués: {len(selected_segments)} segments
        - Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
        """)

# Footer
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("📊 **Olist RFM Analytics** | v2.0")
with col2:
    st.markdown("🔬 **ML Model:** Random Forest")
with col3:
    st.markdown(f"👥 **Total Clients:** {len(rfm_df):,}")
