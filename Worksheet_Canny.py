import snowflake.snowpark as snowpark
from snowflake.snowpark.files import SnowflakeFile
import cv2
import numpy as np
import pandas as pd
import os

def get_orientation_label(angle):
    if angle < 0: angle += 180
    if 45 <= angle <= 135: return "Verticale"
    elif 0 <= angle < 45 or 135 < angle <= 180: return "Horizontale"
    else: return "Diagonale"

def main(session: snowpark.Session):
    # On rafraîchit le stage
    session.sql("ALTER STAGE crack_images REFRESH").collect()
    
    # On crée les dossiers de sortie si nécessaire (logique interne Snowflake)
    # On va lire les fichiers via URL sécurisée
    df_files = session.sql("""
        SELECT 
            RELATIVE_PATH as FILENAME, 
            BUILD_SCOPED_FILE_URL(@crack_images, RELATIVE_PATH) as SCOPED_URL 
        FROM DIRECTORY(@crack_images)
    """).collect()
    
    results = []
    
    for row in df_files:
        filename = row['FILENAME']      # ex: positive/001.jpg
        secure_url = row['SCOPED_URL']
        
        # On ignore les images déjà annotées pour ne pas tourner en rond
        if "annotated" in filename:
            continue

        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        try:
            # --- 1. Lecture ---
            with SnowflakeFile.open(secure_url, 'rb') as f:
                file_bytes = np.asarray(bytearray(f.read()), dtype="uint8")
                img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            
            # --- 2. Détection (Ton modèle) ---
            blurred = cv2.GaussianBlur(img, (5, 5), 0)
            _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # --- 3. Préparation du Dessin ---
            # IMPORTANT : On passe en COULEUR (BGR) pour pouvoir dessiner en ROUGE
            img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            max_area = 0
            orientation = "Indéterminée"
            crack_width = 0
            prediction = "Sain"
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                max_area = cv2.contourArea(largest_contour)
                
                if max_area > 50:
                    # --- C'EST ICI QU'ON DESSINE ---
                    # (0, 0, 255) = Rouge en BGR, 2 = épaisseur du trait
                    cv2.drawContours(img_color, [largest_contour], -1, (0, 0, 255), 2)
                    
                    # (Optionnel) Dessiner aussi l'ellipse pour montrer l'orientation
                    if len(largest_contour) >= 5:
                        ellipse = cv2.fitEllipse(largest_contour)
                        cv2.ellipse(img_color, ellipse, (0, 255, 0), 2) # Ellipse en Vert
                        
                        (_, _), (MA, ma), angle = ellipse
                        orientation = get_orientation_label(angle)
                        crack_width = min(MA, ma)
                    else:
                        rect = cv2.minAreaRect(largest_contour)
                        orientation = get_orientation_label(rect[2])

            # Calcul densité
            edges = cv2.Canny(blurred, 50, 150)
            crack_density = (np.count_nonzero(edges) / edges.size) * 100
            
            if crack_density > 1.0 or (max_area > 100):
                prediction = "FISSURE DÉTECTÉE"
            
            # --- 4. Sauvegarde de l'image annotée ---
            annotated_filename = "N/A"
            
            if prediction == "FISSURE DÉTECTÉE":
                # On nettoie le nom du fichier pour éviter les conflits de dossiers
                simple_name = filename.split('/')[-1] 
                temp_path = f"/tmp/annot_{simple_name}"
                
                # On écrit l'image modifiée sur le disque temporaire de Snowflake
                cv2.imwrite(temp_path, img_color)
                
                # On l'envoie dans le Stage (dossier 'annotated')
                session.file.put(temp_path, "@crack_images/annotated", auto_compress=False, overwrite=True)
                
                # Le nouveau nom dans le stage
                annotated_filename = f"annotated/annot_{simple_name}"

            actual = "Fissuré" if "positive" in filename.lower() else "Sain"
            
            results.append([filename, actual, prediction, crack_density, orientation, float(crack_width), annotated_filename])
            
        except Exception as e:
            results.append([filename, "ERREUR", str(e), 0.0, "N/A", 0.0, "N/A"])

    # --- 5. Retour des résultats ---
    if results:
        df_results = session.create_dataframe(results, schema=["FILENAME", "TYPE_REEL", "PREDICTION_IA", "DENSITE", "ORIENTATION_FISSURE", "LARGEUR_ESTIMEE", "IMAGE_ANNOTEE"])
        df_results.write.mode("overwrite").save_as_table("RESULTATS_VISUELS")
        return df_results
    else:
        return "Aucune image traitée."