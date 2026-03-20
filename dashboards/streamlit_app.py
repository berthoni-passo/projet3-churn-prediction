import streamlit as st
import requests
import plotly.graph_objects as go

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Portail de Rétention Client | MLOps",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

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

# L'URL de notre API locale (tu le changeras par l'IP de ton EC2 plus tard)
API_URL = "http://localhost:8000/api/v1/predict"

# --- TITRE ET DESCRIPTION ---
st.title("🎯 Portail Intelligence Artificielle - Rétention Client")
st.markdown("""
Bienvenue sur l'outil de **prédiction de désabonnement (Churn)**. 
Modifiez les caractéristiques du client à gauche pour évaluer **en temps réel** son risque de départ via notre modèle XGBoost.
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
        with st.spinner("Analyse XGBoost en cours via l'API..."):
            try:
                # Appel POST à l'API FastAPI
                response = requests.post(API_URL, json=customer_data)
                
                if response.status_code == 200:
                    result = response.json()
                    prob = result["churn_probability"]
                    risk_level = result["risk_level"]
                    msg = result["message"]
                    
                    # Déterminer la couleur et le style selon le risque
                    if risk_level == "Élevé":
                        color = "#ff4b4b"
                        css_class = "risk-high"
                        st.error(msg)
                    elif risk_level == "Moyen":
                        color = "#ffa421"
                        css_class = "risk-medium"
                        st.warning(msg)
                    else:
                        color = "#21c354"
                        css_class = "risk-low"
                        st.success(msg)
                    
                    # Jauge Plotly (Gauge Chart) pour impressionner le recruteur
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
                    
                else:
                    st.error(f"Erreur de l'API ({response.status_code}): {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("🚨 Impossible de contacter l'API. Assurez-vous que FastAPI (uvicorn) est bien lancé sur le port 8000.")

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
