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

    # ==========================================
    # 5. Affichage des Résultats de l'IA
    # ==========================================
    st.subheader("Évaluation du Modèle de Machine Learning")
    st.success("Le modèle a été entraîné avec succès !")
    st.write(f"Le score de précision ($R^2$) sur les données d'entraînement est de : **{error_score:.2f}**")

    # Barre latérale pour afficher le statut actuel du projet
    st.sidebar.header("Paramètres de l'application")
    st.sidebar.info("Statut du projet : Semaine 2 - Entraînement du modèle de Machine Learning complété.")

except FileNotFoundError:
    st.error("Erreur : Le fichier 'car data.csv' est introuvable. Veuillez vérifier son emplacement.")
except Exception as e:
    st.error(f"Une erreur inattendue est survenue : {e}")