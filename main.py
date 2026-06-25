import streamlit as st
import pandas as pd

# Configuration de la page
st.set_page_config(
    page_title="Prediction des Prix des Vehicules",
    layout="wide"
)

# Titre principal de l'application
st.title("Application de Prediction des Prix des Vehicules")
st.markdown("---")

# Section 1 : Message d'accueil et Statut
st.subheader("Tableau de Bord - Analyse Exploratoire des Donnees (EDA)")

# Definir les colonnes attendues (Adaptees au fichier car data.csv de Kaggle)
EXPECTED_COLUMNS = [
    "car_name",
    "year",
    "selling_price",
    "present_price",
    "kms_driven",
    "fuel_type",
    "seller_type",
    "transmission",
    "owner"
]

# Tentative de chargement du fichier de données
try:
    # Lecture du fichier CSV
    df = pd.read_csv('car data.csv')
    
    # Normalisation des noms de colonnes (Minuscules et nettoyage)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    
    # Verification des colonnes presentes
    colonnes_presentes = [c for c in EXPECTED_COLUMNS if c in df.columns]
    colonnes_manquantes = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    
    # Garde uniquement les colonnes utiles
    df = df[colonnes_presentes]

    # Message de succes si tout est charge
    st.success("Le jeu de donnees (Dataset) a ete charge et verifie avec succes !")
    
    # Separation en colonnes pour la mise en page de la reussite
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Apercu des premieres lignes :")
        st.dataframe(df.head(5))
        
    with col2:
        st.write("### Dimensions et Informations Generales :")
        st.write(f" - Nombre de lignes : {df.shape[0]}")
        st.write(f" - Nombre de colonnes trouvees : {df.shape[1]}")
        st.write(f" - Colonnes manquantes : {', '.join(colonnes_manquantes) if colonnes_manquantes else 'Aucune'}")

    st.markdown("---")
    
    # Section 2 : Analyse des valeurs manquantes et statistiques
    col3, col4 = st.columns(2)
    
    with col3:
        st.write("### Verification des valeurs manquantes :")
        missing_values = df.isnull().sum().to_frame(name="Valeurs Manquantes")
        st.dataframe(missing_values)
        
    with col4:
        st.write("### Statistiques Descriptives (Prix de vente) :")
        if 'selling_price' in df.columns:
            st.dataframe(df['selling_price'].describe().to_frame(name="Statistiques"))
        else:
            st.warning("La colonne 'selling_price' est introuvable dans le fichier.")

except FileNotFoundError:
    st.info("En attente de la reception du jeu de donnees (Dataset) pour commencer l'analyse.")
    st.error("Erreur : Le fichier 'car data.csv' est introuvable. Veuillez verifier son emplacement.")
except Exception as e:
    st.error(f"Une erreur inattendue est survenue lors du chargement : {e}")

# Barre Laterale (Sidebar) pour les parametres futurs
st.sidebar.header("Parametres de l'application")
st.sidebar.write("Les options de filtrage, de selection des fonctionnalites et de prediction s'afficheront ici lors des prochaines etapes du developpement.")
st.sidebar.markdown("---")
st.sidebar.info("Statut du projet : Semaine 1 - Configuration de l'environnement et analyse exploratoire.")