import streamlit as st 

# Configuration de la page de l'application
st.set_page_config(
    page_title="Predicteur de Prix de Vehicules", 
    layout="wide"
)

# Titre principal de l'application
st.title("Application de Prediction des Prix des Vehicules")
st.markdown("---")

# Message d'accueil et statut du projet
st.subheader("Bienvenue dans votre espace de travail")
st.info("En attente de la reception du jeu de donnees (Dataset) pour commencer l'analyse et l'entrainement du modele.")

# Barre laterale (Sidebar) pour les futurs parametres
st.sidebar.header("Parametres de l'application")
st.sidebar.write("Les options de filtrage et de prediction s'afficheront ici une fois les donnees chargees.")