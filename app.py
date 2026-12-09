import json
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
import gradio as gr

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "classes.json", "r", encoding="utf-8") as f:
    classes_data = json.load(f)

if isinstance(classes_data, dict):
    # Soporta tanto {"0": "clase"} como {"classes": [...]} o {"clase": 0}
    if "classes" in classes_data:
        CLASS_NAMES = classes_data["classes"]
    elif all(k.isdigit() for k in classes_data.keys()):
        CLASS_NAMES = [classes_data[str(i)] for i in range(len(classes_data))]
    else:
        CLASS_NAMES = [k for k, _ in sorted(classes_data.items(), key=lambda x: x[1])]
else:
    CLASS_NAMES = list(classes_data)

with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
    MODEL_CONFIG = json.load(f)

IMG_SIZE = tuple(MODEL_CONFIG.get("img_size", [224, 224]))[:2]
BACKBONE_NAME = MODEL_CONFIG.get("backbone", "Transfer Learning CNN")

model = tf.keras.models.load_model(BASE_DIR / "modelo_wearsort.keras")


def classificar_imagem(imagem: Image.Image):
    if imagem is None:
        return None, {}, "⚠️ Por favor, suba uma imagem ou capture através da câmara."

    img_rgb = imagem.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img_rgb, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)  # O modelo já inclui o pré-processamento interno

    probs = model.predict(batch, verbose=0)[0]
    resultados = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    idx_top = int(np.argmax(probs))
    classe_prevista = CLASS_NAMES[idx_top]
    confianca = float(probs[idx_top]) * 100.0

    resumo = (
        f"### Classe Prevista: **{classe_prevista}**\n"
        f"**Nível de confiança:** `{confianca:.2f}%`\n\n"
        f"*Arquitetura: {BACKBONE_NAME} | Resolução de entrada: {IMG_SIZE[0]}×{IMG_SIZE[1]} px*"
    )
    return imagem, resultados, resumo


with gr.Blocks(title="WearSort — Classificador de Vestuário (IC Fase III)") as demo:
    gr.Markdown(
        """
        # 👕 WearSort — Classificação de Artigos de Vestuário
        **Instituto Superior de Engenharia de Coimbra (ISEC) — Inteligência Computacional (2026/2027)**
        
        Carregue uma fotografia a partir do seu dispositivo ou utilize a câmara/webcam para classificar a peça em tempo real.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            entrada_img = gr.Image(
                type="pil",
                sources=["upload", "webcam"],
                label="Submeter Imagem ou Capturar via Câmara",
            )
            with gr.Row():
                btn_classificar = gr.Button("🔍 Classificar Imagem", variant="primary")
                btn_limpar = gr.ClearButton(value="🗑️ Limpar / Nova Imagem")

        with gr.Column(scale=1):
            saida_img = gr.Image(type="pil", label="Imagem Submetida", interactive=False)
            saida_texto = gr.Markdown("### Aguardando imagem...")
            saida_probs = gr.Label(
                num_top_classes=len(CLASS_NAMES),
                label="Probabilidades por Classe",
            )

    btn_limpar.add([entrada_img, saida_img, saida_probs])
    btn_classificar.click(
        fn=classificar_imagem,
        inputs=entrada_img,
        outputs=[saida_img, saida_probs, saida_texto],
    )
    # Também classifica automaticamente ao carregar ou capturar imagem
    entrada_img.change(
        fn=classificar_imagem,
        inputs=entrada_img,
        outputs=[saida_img, saida_probs, saida_texto],
    )

if __name__ == "__main__":
    demo.launch()