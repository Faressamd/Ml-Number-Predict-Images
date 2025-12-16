# app.py
import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image, ImageOps

# -------------------------------
# Titre
# -------------------------------
st.title("🧘 Yoga / Chiffre Classifier")
st.write("Télécharge une image, elle sera automatiquement adaptée au modèle (fond noir / chiffre blanc).")

# -------------------------------
# Charger le modèle
# -------------------------------
@st.cache_resource
def load_your_model():
    return load_model("mon_model.h5")

model = load_your_model()
st.success("✅ Modèle chargé avec succès !")

# -------------------------------
# Prétraitement STRICT MNIST
# -------------------------------
def preprocess_image(img, target_size=(28, 28)):
    # 1️⃣ Grayscale
    img = img.convert("L")

    # 2️⃣ Redimensionner
    img = img.resize(target_size)

    # 3️⃣ Convertir en array
    img_array = np.array(img)

    # 4️⃣ Seuillage (binarisation)
    img_array = np.where(img_array > 128, 255, 0).astype(np.uint8)

    # 5️⃣ Vérifier si inversion nécessaire
    # Si fond clair → on inverse
    if np.mean(img_array) > 127:
        img_array = 255 - img_array

    # 6️⃣ Normalisation
    img_array = img_array / 255.0

    # 7️⃣ Reshape pour le modèle
    img_array = img_array.reshape(1, 28, 28, 1)

    return img_array, img_array.reshape(28, 28)

# -------------------------------
# Upload image
# -------------------------------
uploaded_file = st.file_uploader("📸 Choisis une image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    # Prétraitement
    img_array, processed_img = preprocess_image(image)

    # Afficher image transformée
    st.image(
        processed_img,
        caption="Image après prétraitement (fond noir / chiffre blanc)",
        use_container_width=True
    )

    # Prédiction
    pred = model.predict(img_array)
    predicted_class = np.argmax(pred)

    st.success(f"✅ Classe prédite : {predicted_class}")
