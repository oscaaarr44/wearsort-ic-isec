import json
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
import streamlit as st

st.set_page_config(page_title="WearSort — IC Fase III", page_icon="👕", layout="centered")
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def carregar_recursos():
    with open(BASE_DIR / "classes.json", "r", encoding="utf-8") as f:
        classes_data = json.load(f)
    if isinstance(classes_data, dict):
        if "classes" in classes_data:
            class_names = classes_data["classes"]
        elif all(k.isdigit() for k in classes_data.keys()):
            class_names = [classes_data[str(i)] for i in range(len(classes_data))]
        else:
            class_names = [k for k, _ in sorted(classes_data.items(), key=lambda x: x[1])]
    else:
        class_names = list(classes_data)

    with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = tf.keras.models.load_model(BASE_DIR / "modelo_wearsort.keras")
    return model, class_names, cfg

model, CLASS_NAMES, MODEL_CONFIG = carregar_recursos()
IMG_SIZE = tuple(MODEL_CONFIG.get("img_size", [224, 224]))[:2]

st.title("👕 WearSort — Classificação de Vestuário")
st.caption("ISEC — Inteligência Computacional (2026/2027) | Transfer Learning & Deployment")

aba_upload, aba_camara = st.tabs(["📁 Carregar Imagem", "📷 Capturar via Câmara"])
imagem_submetida = None

with aba_upload:
    ficheiro = st.file_uploader("Selecione uma imagem (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if ficheiro is not None:
        imagem_submetida = Image.open(ficheiro)

with aba_camara:
    foto = st.camera_input("Tire uma fotografia da peça de vestuário")
    if foto is not None:
        imagem_submetida = Image.open(foto)

if imagem_submetida is not None:
    st.image(imagem_submetida, caption="Imagem Submetida", use_container_width=True)
    img_rgb = imagem_submetida.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.asarray(img_rgb, dtype=np.float32), axis=0)
    probs = model.predict(batch, verbose=0)[0]

    idx_top = int(np.argmax(probs))
    st.success(f"**Classe Prevista:** {CLASS_NAMES[idx_top]} ({probs[idx_top]*100:.2f}%)")

    st.subheader("Probabilidades por Classe")
    ordenado = sorted(zip(CLASS_NAMES, probs), key=lambda x: x[1], reverse=True)
    for classe, p in ordenado:
        st.write(f"**{classe}** — `{p*100:.2f}%`")
        st.progress(float(p))
