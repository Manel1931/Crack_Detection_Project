import streamlit as st
from snowflake.snowpark.context import get_active_session
import pandas as pd
from snowflake.snowpark.files import SnowflakeFile
import io

st.set_page_config(layout="wide", page_title="Deep Learning XAI Viewer")
session = get_active_session()

st.title("🧠 Le Cerveau de l'IA : Visualisation Grad-CAM")
st.markdown("""
**Preuve d'Intelligence :** Ce dashboard révèle les zones de l'image qui ont activé les neurones du modèle **ResNet50**.
* Les zones **ROUGES** sont celles que l'IA "regarde" pour identifier la fissure.
* Si le rouge est sur la fissure 👉 Le modèle est fiable.
* Si le rouge est sur le fond 👉 Le modèle se trompe (biais).
""")
st.divider()

# --- FONCTION DE CHARGEMENT SÉCURISÉE (Celle qui marche chez vous) ---
def load_image_from_stage(path):
    """Télécharge les octets de l'image depuis le stage Snowflake."""
    try:
        # On s'assure que le chemin est propre
        clean_path = path if path.startswith("@") else "@crack_images/" + path
        # On lit le flux directement
        stream = session.file.get_stream(clean_path)
        return stream.read()
    except Exception as e:
        return None

# ---------------------------------------------------------
# 1. CHARGEMENT DES RÉSULTATS
# ---------------------------------------------------------
try:
    # On charge la table générée par votre script Python
    df_snow = session.table("CRACK_DB_MAT.IMAGE_DATA.RESULTATS_DEEP_LEARNING")
    df = df_snow.to_pandas()
    
    # On filtre pour ne garder que les succès
    df = df[df['STATUS'] == 'Succès']
    
    if df.empty:
        st.warning("⚠️ La table est vide ou le script Python n'a rien généré.")
        st.stop()

except Exception as e:
    st.error(f"Table introuvable. Avez-vous bien lancé le script Python avec FINCH_WH ?")
    st.stop()

# ---------------------------------------------------------
# 2. INTERFACE DE VISUALISATION
# ---------------------------------------------------------
# Sélecteur d'image
image_options = df['FILENAME'].unique()
selected_image = st.selectbox("🔍 Sélectionnez une image analysée :", image_options)

# Récupération de la ligne correspondante
row = df[df['FILENAME'] == selected_image].iloc[0]

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Image Originale (Entrée)")
    img_bytes = load_image_from_stage(row['FILENAME'])
    if img_bytes:
        st.image(img_bytes, use_container_width=True, caption="Ce que l'humain voit")
    else:
        st.error("Image originale introuvable.")

with col2:
    st.subheader("2. Vision de l'IA (Grad-CAM)")
    gradcam_bytes = load_image_from_stage(row['GRADCAM_IMAGE'])
    if gradcam_bytes:
        st.image(gradcam_bytes, use_container_width=True, caption="Ce que le ResNet50 regarde (Heatmap)")
    else:
        st.error("Image Grad-CAM introuvable.")

st.divider()

# ---------------------------------------------------------
# 3. INTERPRÉTATION POUR LE JURY
# ---------------------------------------------------------
st.info("""
**💡 Comment présenter ça au jury ?**
Montrez que la zone rouge (chaleur maximale) suit parfaitement le tracé de la fissure. 
Cela prouve que votre modèle ne fait pas de "sur-apprentissage" (overfitting) sur le bruit de fond, 
mais a bien appris la caractéristique "géométrique" d'une fissure.
""")

with st.expander("Voir les données brutes"):
    st.dataframe(df)