import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# ==========================================
# 1. Configuration et Titre de l'Application
# ==========================================
st.title("Application de Prédiction des Prix des Véhicules")
st.write("Bienvenue dans votre application de Data Science et Machine Learning.")

# ==========================================
# 2. Chargement des Données (Semaine 1)
# ==========================================
@st.cache_data
def load_data():
    # Chargement du fichier CSV
    data = pd.read_csv('car data.csv')
    return data

try:
    df = load_data()
    
    # Affichage d'un aperçu des données
    st.subheader("Aperçu des données des véhicules")
    st.dataframe(df.head())
    
    # Affichage des statistiques descriptives
    st.subheader("Statistiques Descriptives (Prix de vente)")
    st.dataframe(df['Selling_Price'].describe().to_frame(name="Statistiques"))

    # ==========================================
    # 3. Prétraitement des Données (Semaine 2)
    # ==========================================
    # Encodage : Remplacement des valeurs textuelles par des valeurs numériques
    df.replace({'Fuel_Type': {'Petrol': 0, 'Diesel': 1, 'CNG': 2}}, inplace=True)
    df.replace({'Seller_Type': {'Dealer': 0, 'Individual': 1}}, inplace=True)
    df.replace({'Transmission': {'Manual': 0, 'Automatic': 1}}, inplace=True)

    # Séparation des fonctionnalités (X) et de la cible (Y)
    # Nous supprimons 'Car_Name' car c'est du texte non prédictif, et 'Selling_Price' car c'est la cible
    X = df.drop(['Car_Name', 'Selling_Price'], axis=1)
    Y = df['Selling_Price']

    # Division des données : 80% pour l'entraînement et 20% pour le test
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

    # ==========================================
    # 4. Entraînement du Modèle d'IA (Semaine 2)
    # ==========================================
    # Initialisation du modèle de Régression Linéaire
    model = LinearRegression()
    
    # Entraînement du modèle
    model.fit(X_train, Y_train)

    # Evaluation du modèle sur les données d'entraînement
    training_data_prediction = model.predict(X_train)
    error_score = metrics.r2_score(Y_train, training_data_prediction)

# ------------------------------------------------------------------
    # 6. Partie Semaine 3 : Interface de Prédiction pour l'utilisateur
    # ------------------------------------------------------------------
    st.write("---")
    st.subheader("Predire le Prix d'un Vehicule")
    st.write("Veuillez saisir les caracteristiques du vehicule pour estimer son prix :")

    # Creation des colonnes pour aligner les champs de saisie
    col1, col2 = st.columns(2)

    with col1:
        Present_Price = st.number_input("Prix actuel en concession (en Lakhs, ex: 5.59) :", min_value=0.0, value=5.0, step=0.1)
        Kms_Driven = st.number_input("Kilometrage parcouru (Kms) :", min_value=0, value=20000, step=500)
        Year = st.number_input("Annee de fabrication :", min_value=2000, max_value=2026, value=2015, step=1)

    with col2:
        Fuel_Type = st.selectbox("Type de Carburant :", options=["Petrol", "Diesel", "CNG"])
        Seller_Type = st.selectbox("Type de Vendeur :", options=["Dealer", "Individual"])
        Transmission = st.selectbox("Type de Transmission :", options=["Manual", "Automatic"])
        Owner = st.number_input("Nombre de proprietaires precedents :", min_value=0, max_value=3, value=0, step=1)

    # Encodage des variables categorielles (Conversion en valeurs numeriques)
    fuel_dict = {"Petrol": 0, "Diesel": 1, "CNG": 2}
    seller_dict = {"Dealer": 0, "Individual": 1}
    trans_dict = {"Manual": 0, "Automatic": 1}

    # Calcul de l'age du vehicule (Annee actuelle 2026)
    Car_Age = 2026 - Year

    # Bouton pour declencher la prediction
    if st.button("Estimer le Prix"):
        # Organisation des donnees dans le meme ordre que le modele d'entrainement
        user_data = [[Present_Price, Kms_Driven, fuel_dict[Fuel_Type], seller_dict[Seller_Type], trans_dict[Transmission], Owner, Car_Age]]
        
        # Execution de la prediction avec le modele entraine
        prediction = model.predict(user_data)
        
        # Affichage du resultat
        st.success(f"Le prix estime du vehicule est de : {prediction[0]:.2f} Lakhs")

    # Barre laterale pour afficher le statut final du projet
    st.sidebar.header("Parametres de l'application")
    st.sidebar.info("Statut du projet : Semaine 3 - Application Finale Prete")

except FileNotFoundError:
    st.error("Erreur : Le fichier 'car data.csv' est introuvable. Veuillez verifier son emplacement.")
except Exception as e:
    st.error(f"Une erreur inattendue est survenue : {e}")
