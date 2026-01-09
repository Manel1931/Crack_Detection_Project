import streamlit as st
from snowflake.snowpark.context import get_active_session
import pandas as pd
from snowflake.snowpark.files import SnowflakeFile
import io

# ---------------------------------------------------------
# 1. CONFIGURATION ET CONNEXION
# ---------------------------------------------------------
st.set_page_config(layout="wide", page_title="Crack Detection AI - Visual")
session = get_active_session()

st.title("🏗️ Analyse & Visualisation des Fissures")
st.markdown("""
**Système d'IA complet : Détection, Classification, Caractérisation et Visualisation.**
*Les fissures détectées sont entourées en ROUGE, l'orientation est calculée en VERT.*
""")
st.divider()

# --- FONCTION CORRIGÉE (LE CŒUR DU FIX) ---
def load_image_from_stage(path):
    """
    Lit les données brutes de l'image depuis le stage et retourne des BYTES.
    Cela évite l'erreur 'SfStream object has no attribute format'.
    """
    try:
        # On vérifie si le chemin commence par @, sinon on l'ajoute
        # On nettoie aussi le chemin pour éviter les doubles slashs éventuels
        clean_path = path if path.startswith("@") else "@crack_images/" + path
        
        # On utilise 'with' pour ouvrir et fermer proprement le fichier
        stream = session.file.get_stream(clean_path)
        return stream.read() # <--- LE FIX EST ICI : On lit tout de suite en mémoire
            
    except Exception as e:
        # En cas d'erreur, on retourne None pour ne pas faire planter l'app
        return None

# ---------------------------------------------------------
# 2. CHARGEMENT DES DONNÉES (Table RESULTATS_VISUELS)
# ---------------------------------------------------------
try:
    tableName = "CRACK_DB_MAT.IMAGE_DATA.RESULTATS_VISUELS"
    df_snow = session.table(tableName)
    df = df_snow.to_pandas()
    
    if df.empty:
        st.warning("⚠️ La table de résultats est vide.")
        st.stop()

except Exception as e:
    st.error(f"❌ Impossible de trouver la table '{tableName}'. Avez-vous lancé le script Python ?")
    st.stop()

# ---------------------------------------------------------
# 3. KPIs (PERFORMANCE GLOBALE)
# ---------------------------------------------------------
st.header("1. Performance du Modèle")

total_images = len(df)
fissures_detectees = len(df[df['PREDICTION_IA'] == 'FISSURE DÉTECTÉE'])

correct_predictions = len(df[
    ((df['TYPE_REEL'].str.contains('Fissuré')) & (df['PREDICTION_IA'] == 'FISSURE DÉTECTÉE')) |
    ((df['TYPE_REEL'].str.contains('Sain')) & (df['PREDICTION_IA'] == 'Sain'))
])
accuracy = (correct_predictions / total_images) * 100 if total_images > 0 else 0

col1, col2, col3 = st.columns(3)
col1.metric("📸 Images Analysées", total_images)
col2.metric("🔴 Fissures Détectées (IA)", fissures_detectees)
col3.metric("🎯 Précision Globale", f"{accuracy:.1f}%")

st.divider()

# ---------------------------------------------------------
# 4. VISUALISATION DES RÉSULTATS (AVANT / APRÈS)
# ---------------------------------------------------------
st.header("2. Inspection Visuelle (Avant/Après)")
st.caption("Comparez l'image originale avec l'analyse de l'algorithme.")

fissures_only = df[df['PREDICTION_IA'] == 'FISSURE DÉTECTÉE']

if not fissures_only.empty:
    image_to_show = st.selectbox("🔍 Choisir une fissure à inspecter :", fissures_only['FILENAME'])
    row = fissures_only[fissures_only['FILENAME'] == image_to_show].iloc[0]
    
    col_orig, col_annot = st.columns(2)
    
    # --- COLONNE GAUCHE : ORIGINAL ---
    with col_orig:
        st.subheader("Image Originale")
        # Appel de la fonction corrigée
        img_bytes = load_image_from_stage(row['FILENAME'])
        
        if img_bytes:
            st.image(img_bytes, use_container_width=True)
        else:
            st.error(f"Fichier introuvable : {row['FILENAME']}")
            
        m1, m2, m3 = st.columns(3)
        m1.metric("Type Réel", row['TYPE_REEL'])
        m2.metric("Densité", f"{row['DENSITE']:.2f}%")
        m3.metric("Largeur Est.", f"{row['LARGEUR_ESTIMEE']:.1f} px")

    # --- COLONNE DROITE : ANNOTÉE PAR L'IA ---
    with col_annot:
        st.subheader("Détection IA")
        if row['IMAGE_ANNOTEE'] != "N/A":
            # Appel de la fonction corrigée
            annot_bytes = load_image_from_stage(row['IMAGE_ANNOTEE'])
            
            if annot_bytes:
                st.image(annot_bytes, caption="Rouge=Contour, Vert=Orientation", use_container_width=True)
            else:
                st.warning("Image annotée introuvable (vérifiez le dossier annotated/).")
        else:
            st.info("Pas d'annotation pour cette image.")
            
        st.metric("Prédiction IA", row['PREDICTION_IA'], delta=row['ORIENTATION_FISSURE'])

else:
    st.info("Aucune fissure détectée par l'IA à afficher.")

st.divider()

# ---------------------------------------------------------
# 5. STATISTIQUES DE CLASSIFICATION
# ---------------------------------------------------------
st.header("3. Statistiques des Pathologies")

if not fissures_only.empty:
    col_graph1, col_graph2 = st.columns(2)

    with col_graph1:
        st.subheader("🧭 Classification (Orientation)")
        st.bar_chart(fissures_only['ORIENTATION_FISSURE'].value_counts(), color="#FF4B4B")

    with col_graph2:
        st.subheader("📏 Gravité (Largeur vs Densité)")
        st.scatter_chart(
            fissures_only, 
            x='DENSITE', 
            y='LARGEUR_ESTIMEE',
            color='ORIENTATION_FISSURE', 
            size='LARGEUR_ESTIMEE'
        )

# ---------------------------------------------------------
# 6. TABLEAU DE DONNÉES
# ---------------------------------------------------------
st.header("4. Explorateur de Données")
with st.expander("Voir le tableau complet"):
    st.dataframe(df, use_container_width=True)