import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os
import pickle

# --- FONCTION DE CHARGEMENT DES MODÈLES (Cachée pour la performance) ---
@st.cache_resource
def load_ml_components():
    try:
        with open("models/churn_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("models/preprocessor.pkl", "rb") as f:
            preprocessor = pickle.load(f)
        return model, preprocessor
    except Exception as e:
        st.error(f"Fichiers modèles introuvables. Lancez d'abord l'entraînement. Erreur: {e}")
        return None, None

model, preprocessor = load_ml_components()

# Vérification du fichier image pour l'onglet
if os.path.exists("dashboards/logo.png.png"):
    page_icon_config = "dashboards/logo.png.png"
elif os.path.exists("dashboards/logo.png"):
    page_icon_config = "dashboards/logo.png"
else:
    page_icon_config = "🎯"

# --- CSS PERSONNALISÉ POUR UN LOOK PRO ---
st.markdown("""
<style>
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #1e1e1e;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
    }
    .risk-high { color: #ff4b4b; font-weight: bold; font-size: 24px; }
    .risk-medium { color: #ffa421; font-weight: bold; font-size: 24px; }
    .risk-low { color: #21c354; font-weight: bold; font-size: 24px; }
</style>
""", unsafe_allow_html=True)

# --- TITRE ET DESCRIPTION ---
col_logo, col_title = st.columns([1, 10])

with col_logo:
    # Affiche le logo s'il existe
    if os.path.exists("dashboards/logo.png.png"):
        st.image("dashboards/logo.png.png", width=70)
    else:
        st.markdown("<h1 style='text-align: center'>🎯</h1>", unsafe_allow_html=True)

with col_title:
    st.title("Portail Intelligence Artificielle - Rétention Client")

st.markdown("""
Bienvenue sur l'outil d'Intelligence Artificielle dédié au **secteur des Télécommunications**. 
Cet outil permet d'anticiper le **risque de désabonnement (Churn)** d'un abonné (forfaits mobile, internet, TV). 

Modifiez les services et le profil du client dans le menu de gauche pour évaluer **en temps réel** la probabilité qu'il quitte l'opérateur, grâce à notre modèle de Machine Learning (*XGBoost*).
""")
st.divider()

# --- BARRE LATÉRALE : SAISIE DES DONNÉES ---
st.sidebar.header("👤 Profil du Client")
st.sidebar.markdown("Modifiez les paramètres pour voir l'impact sur le risque.")

with st.sidebar.expander("📝 1. Démographie", expanded=True):
    gender = st.selectbox("Genre", ["Male", "Female"])
    senior = st.selectbox("Senior (+65 ans)", ["No", "Yes"])
    partner = st.selectbox("En couple", ["No", "Yes"])
    dependents = st.selectbox("Personnes à charge", ["No", "Yes"])

with st.sidebar.expander("🛠️ 2. Services Souscrits", expanded=False):
    phone_sec = st.selectbox("Service Téléphonique", ["Yes", "No"])
    multi_lines = st.selectbox("Lignes Multiples", ["No", "Yes", "No phone service"] if phone_sec == "Yes" else ["No phone service"])
    internet = st.selectbox("Type d'Internet", ["Fiber optic", "DSL", "No"])
    
    if internet != "No":
        sec_opts = ["No", "Yes"]
    else:
        sec_opts = ["No internet service"]
        
    on_sec = st.selectbox("Sécurité en ligne", sec_opts)
    on_bak = st.selectbox("Sauvegarde en ligne", sec_opts)
    dev_prot = st.selectbox("Protection matériel", sec_opts)
    tech_sup = st.selectbox("Support technique", sec_opts)
    tv = st.selectbox("Streaming TV", sec_opts)
    movies = st.selectbox("Streaming Films", sec_opts)

with st.sidebar.expander("💳 3. Contrat & Financement", expanded=False):
    contract = st.selectbox("Type de contrat", ["Month-to-month", "One year", "Two year"])
    tenure = st.slider("Ancienneté (mois)", min_value=0, max_value=72, value=12)
    paperless = st.selectbox("Facture électronique", ["Yes", "No"])
    payment = st.selectbox("Moyen de paiement", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charge = st.number_input("Facture Mensuelle ($)", min_value=15.0, max_value=120.0, value=70.0)
    total_charge = st.number_input("Total Facturé ($)", min_value=15.0, max_value=8500.0, value=monthly_charge * tenure)

# --- CONSTRUCTION DU DICTIONNAIRE DE REQUÊTE ---
customer_data = {
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_sec,
    "MultipleLines": multi_lines,
    "InternetService": internet,
    "OnlineSecurity": on_sec,
    "OnlineBackup": on_bak,
    "DeviceProtection": dev_prot,
    "TechSupport": tech_sup,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly_charge,
    "TotalCharges": total_charge
}

# --- AFFICHAGE PRINCIPAL ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Analyse du profil actuel")
    
    # Bouton pour lancer la prédiction
    analyze_btn = st.button("🚀 Analyser ce profil client", type="primary", use_container_width=True)
    
    if analyze_btn:
        if model is None:
            st.error("Modèle non chargé, impossible de faire la prédiction.")
        else:
            with st.spinner("Analyse XGBoost en cours..."):
                try:
                    # 1. Convertir en DataFrame
                    df = pd.DataFrame([customer_data])
                    
                    # 2. Refaire exactement le Feature Engineering
                    df["ChargesPerMonth"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
                    df["TenureGroup"] = pd.cut(
                        df["tenure"], bins=[0, 12, 24, 48, float("inf")],
                        labels=[0, 1, 2, 3], include_lowest=True
                    ).astype(int)
                    
                    # Ordre strict des colonnes pour le StandardScaler/OneHot
                    cat_cols = [
                        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                        "PaperlessBilling", "PaymentMethod"
                    ]
                    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "ChargesPerMonth", "TenureGroup"]
                    df = df[cat_cols + num_cols]
                    
                    # 3. Prédiction
                    X_transformed = preprocessor.transform(df)
                    prob = float(model.predict_proba(X_transformed)[0][1])
                    
                    # 4. Règles métier
                    if prob < 0.30:
                        risk_level = "Faible"
                        color = "#21c354"
                        msg = f"Ce client a peu de risque de partir ({prob:.0%} de probabilité)."
                        st.success(msg)
                    elif prob < 0.60:
                        risk_level = "Moyen"
                        color = "#ffa421"
                        msg = f"Ce client présente un risque modéré de churn ({prob:.0%} de probabilité). Un suivi est conseillé."
                        st.warning(msg)
                    else:
                        risk_level = "Élevé"
                        color = "#ff4b4b"
                        msg = f"⚠️ Ce client est à très haut risque de churn ({prob:.0%} de probabilité) ! Une action de rétention est recommandée."
                        st.error(msg)
                    
                    # Jauge Plotly (Gauge Chart)
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = prob * 100,
                        title = {'text': "Probabilité de Churn (%)", 'font': {'size': 24}},
                        number = {'suffix': "%", 'font': {'size': 40, 'color': color}},
                        gauge = {
                            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                            'bar': {'color': color},
                            'bgcolor': "rgba(0,0,0,0)",
                            'borderwidth': 2,
                            'bordercolor': "gray",
                            'steps': [
                                {'range': [0, 30], 'color': "rgba(33, 195, 84, 0.2)"},
                                {'range': [30, 60], 'color': "rgba(255, 164, 33, 0.2)"},
                                {'range': [60, 100], 'color': "rgba(255, 75, 75, 0.2)"}],
                        }
                    ))
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Une erreur est survenue lors de l'analyse : {e}")

with col2:
    st.subheader("Informations Business")
    st.info("""
    **Comment interpréter ces résultats ?**
    - **Risque < 30% :** Client fidèle. Aucune action requise.
    - **Risque 30-60% :** Client hésitant. À surveiller.
    - **Risque > 60% :** Alerte rouge. Action de rétention immédiate (ex: appel du service fidélisation).
    """)
    
    st.markdown("### Synthèse des coûts")
    st.metric(label="Revenu mensuel", value=f"{monthly_charge}$")
    st.metric(label="Revenu total généré", value=f"{total_charge}$")
