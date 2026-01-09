import snowflake.snowpark as snowpark
from snowflake.snowpark.files import SnowflakeFile
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import os
import shutil

# --- CLASSIGICATION & GRAD-CAM ---
class ResNetClassifier:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self.target_layer = self.model.layer4[-1]
        self._register_hooks()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def _save_activation(self, module, input, output):
        self.activations = output

    def _register_hooks(self):
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def predict_and_explain(self, img_tensor):
        # 1. Prédiction (Forward)
        output = self.model(img_tensor)
        
        # On récupère le score de confiance maximal (peu importe la classe détectée)
        # Si le modèle est confiant, c'est qu'il voit un objet net (Fissure)
        # Si le modèle hésite, c'est du fond (Sain)
        probs = F.softmax(output, dim=1)
        confidence, _ = torch.max(probs, 1)
        
        # 2. Explication (Backward - Grad-CAM)
        target_category = output.argmax(dim=1).item()
        score = output[:, target_category]
        self.model.zero_grad()
        score.backward()
        
        gradients = self.gradients[0]
        activations = self.activations[0]
        weights = torch.mean(gradients, dim=(1, 2), keepdim=True)
        heatmap = torch.sum(weights * activations, dim=0).squeeze()
        heatmap = F.relu(heatmap)
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        # SCORE DE CLASSIFICATION "MAISON"
        # On calcule la netteté de la heatmap (Ecart-type)
        # Une fissure crée une ligne rouge nette (Ecart-type élevé)
        # Un mur sain crée une tache floue (Ecart-type faible)
        heatmap_numpy = heatmap.detach().cpu().numpy()
        attention_score = np.std(heatmap_numpy) * 100 
        
        return heatmap_numpy, float(attention_score)

def main(session: snowpark.Session):
    # --- CHARGEMENT MODÈLE ---
    model = models.resnet50(weights=None) 
    try:
        df_model_file = session.sql("SELECT BUILD_SCOPED_FILE_URL(@crack_images, RELATIVE_PATH) as SCOPED_URL FROM DIRECTORY(@crack_images) WHERE RELATIVE_PATH LIKE '%.pth' LIMIT 1").collect()
        if not df_model_file: return session.create_dataframe([["ERREUR", "Fichier .pth introuvable"]], schema=["TYPE", "MSG"])
        
        with SnowflakeFile.open(df_model_file[0]['SCOPED_URL'], 'rb') as f_in:
            with open("/tmp/resnet50.pth", 'wb') as f_out: shutil.copyfileobj(f_in, f_out)
        
        model.load_state_dict(torch.load("/tmp/resnet50.pth"))
        model.eval()
    except Exception as e:
        return session.create_dataframe([["ERREUR", str(e)]], schema=["TYPE", "MSG"])

    classifier = ResNetClassifier(model)
    
    # --- SCAN IMAGES ---
    session.sql("ALTER STAGE crack_images REFRESH").collect()
    df_files = session.sql("SELECT RELATIVE_PATH as FILENAME, BUILD_SCOPED_FILE_URL(@crack_images, RELATIVE_PATH) as SCOPED_URL FROM DIRECTORY(@crack_images)").collect()
    
    results = []
    limit_counter = 0
    MAX_IMAGES = 20 # On traite 20 images pour avoir assez de stats pour la comparaison
    
    for row in df_files:
        if limit_counter >= MAX_IMAGES: break
        filename = row['FILENAME']
        if not filename.lower().endswith(('.jpg', '.png')) or "gradcam" in filename: continue

        try:
            with SnowflakeFile.open(row['SCOPED_URL'], 'rb') as f:
                img = cv2.imdecode(np.asarray(bytearray(f.read()), dtype="uint8"), cv2.IMREAD_COLOR)
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            preprocess = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
            input_tensor = preprocess(img_rgb).unsqueeze(0)
            input_tensor.requires_grad = True
            
            # --- LE COEUR DU SUJET : PREDICTION ---
            heatmap, score_resnet = classifier.predict_and_explain(input_tensor)
            
            # Sauvegarde image
            h, w = img_rgb.shape[:2]
            heatmap_resized = cv2.resize(heatmap, (w, h))
            heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            superimposed = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
            
            path_out = f"/tmp/res_{filename.split('/')[-1]}"
            cv2.imwrite(path_out, superimposed)
            session.file.put(path_out, "@crack_images/gradcam_resnet", auto_compress=False, overwrite=True)
            
            # On détermine la classe prédite selon le score (Seuil arbitraire qui sera ajusté dans Streamlit)
            prediction_text = "FISSURE" if score_resnet > 10.0 else "SAIN"
            
            results.append([filename, f"gradcam_resnet/res_{filename.split('/')[-1]}", score_resnet, prediction_text])
            limit_counter += 1
            
        except Exception as e:
            results.append([filename, "ERROR", 0.0, str(e)])

    if results:
        df = session.create_dataframe(results, schema=["FILENAME", "GRADCAM_IMAGE", "SCORE_RESNET", "PREDICTION_RESNET"])
        df.write.mode("overwrite").save_as_table("RESULTATS_FINAUX_COMPARAISON")
        return df
    else:
        return session.create_dataframe([["INFO", "Rien traité"]], schema=["TYPE", "MSG"])