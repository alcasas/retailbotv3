import os

# Optimizar arranque y reducir consumo de memoria de TensorFlow en Cloud Run
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import re
import joblib
import nltk
import numpy as np
import pandas as pd
import gradio as gr
from PIL import Image
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from tensorflow import keras

# stop words en espanol
nltk.download("stopwords", quiet=True)

stop_words_es = set(stopwords.words("spanish")) - {"no", "ni", "nunca", "sin"}
stemmer = SnowballStemmer("spanish")


def limpiar_y_normalizar(textos):
    resultados = []
    for s in textos:
        s_norm = re.sub(r"[^a-záéíóúñ0-9\s]", "", str(s).lower())
        tokens = re.findall(r"\b\w+\b", s_norm)
        tokens_proc = [stemmer.stem(t) for t in tokens if t not in stop_words_es]
        resultados.append(" ".join(tokens_proc))
    return resultados

# multimodal
class RetailBotMultimodal:
    def __init__(self, ruta_modelo_texto, ruta_modelo_img, clases_vis, umbral_confianza=0.60):
        self.modelo_texto = joblib.load(ruta_modelo_texto)
        self.modelo_img = keras.models.load_model(ruta_modelo_img)
        self.clases_vis = clases_vis
        self.umbral = umbral_confianza
        self.patron_sku = r"([A-Z]{3,4}-[A-Z0-9]+-[A-Z]+)"
        self.mapa_prefijos = {
            "CPU": "cpu",
            "GPU": "gpu",
            "LAP": "laptop",
            "PER": "perifericos"
        }

    def clasificar_imagen(self, ruta_imagen):
        img = keras.utils.load_img(ruta_imagen, target_size=(224, 224))
        arr = keras.utils.img_to_array(img)
        lote = np.expand_dims(arr, axis=0)
        preds = self.modelo_img.predict(lote, verbose=0)[0]
        idx = int(np.argmax(preds))
        return self.clases_vis[idx], float(preds[idx])

    def procesar_interaccion(self, mensaje_usuario, ruta_imagen=None):
        intencion = self.modelo_texto.predict([mensaje_usuario])[0]

        clase_visual, confianza = None, 0.0
        if ruta_imagen:
            clase_visual, confianza = self.clasificar_imagen(ruta_imagen)

        respuesta = self._generar_respuesta(intencion, mensaje_usuario, clase_visual, confianza)

        return {
            "entrada_texto": mensaje_usuario,
            "entrada_imagen": ruta_imagen,
            "intencion_detectada": intencion,
            "clase_visual": clase_visual,
            "confianza_visual": round(confianza, 4),
            "respuesta_sistema": respuesta
        }

    def _generar_respuesta(self, intencion, texto, clase_vis, conf):
        if clase_vis is not None and conf < self.umbral:
            return (
                f"⚠️ Intención detectada: '{intencion}', pero la imagen no se identifica bien "
                f"({conf:.1%}, posible clase '{clase_vis}'). Adjunta una imagen más clara para validar."
            )

        if intencion == "validar_sku":
            match = re.search(self.patron_sku, texto.upper())
            if not match:
                return "❌ ERROR: No se detectó un SKU con formato válido (CAT-MODELO-MARCA)."
            sku = match.group()
            prefijo = sku.split("-")[0]
            cat_esperada = self.mapa_prefijos.get(prefijo)

            if clase_vis:
                if cat_esperada == clase_vis:
                    return (
                        f"✅ VALIDACIÓN MULTIMODAL EXITOSA: El SKU '{sku}' es válido y "
                        f"coincide con el componente detectado: '{clase_vis.upper()}' (confianza: {conf:.1%})."
                    )
                else:
                    return (
                        f"🚨 ALERTA DE DISCREPANCIA: El SKU '{sku}' indica categoría '{cat_esperada}', "
                        f"pero la imagen es de un componente tipo '{clase_vis.upper()}' (confianza: {conf:.1%}). Verifica la etiqueta."
                    )
            return f"✅ Formato de SKU '{sku}' válido (adjunta foto del componente para verificación física)."

        elif intencion == "registro_inventario":
            numeros = re.findall(r"\b(\d+)\b", texto)
            cant = numeros[0] if numeros else "1"
            if clase_vis:
                return (
                    f"✅ INVENTARIO REGISTRADO: Se añadieron {cant} unidad(es) de la categoría "
                    f"'{clase_vis.upper()}' identificada visualmente (confianza: {conf:.1%})."
                )
            return "⚠️ Indica la cantidad y adjunta una imagen del lote para automatizar el registro."

        elif intencion == "identificar_componente":
            if clase_vis:
                prefijo_sug = [k for k, v in self.mapa_prefijos.items() if v == clase_vis][0]
                return (
                    f"🔍 COMPONENTE IDENTIFICADO: La pieza corresponde a '{clase_vis.upper()}' "
                    f"(confianza: {conf:.1%}). Prefijo SKU sugerido para etiquetado: '{prefijo_sug}-MODELO-MARCA'."
                )
            return "Por favor adjunta una fotografía del componente para identificar su categoría."

        elif intencion == "consulta_categorias":
            return "📋 Categorías soportadas (texto y visión): CPU (Procesadores), GPU (Tarjetas de Video), LAP (Laptops) y PER (Periféricos)."

        else:
            return "🤖 ¡Hola! Soy RetailBot v3.0 (Multimodal). Envíame un mensaje y una foto del componente para validar SKU, identificar piezas o registrar inventario."

# modelos
CLASES_HARDWARE = ["cpu", "gpu", "laptop", "perifericos"]

bot_v2 = RetailBotMultimodal(
    ruta_modelo_texto="modelos/clasificador_texto.joblib",
    ruta_modelo_img="modelos/clasificador_imagenes.keras",
    clases_vis=CLASES_HARDWARE
)


def extraer_caracteristicas(imagen_pil):
    imagen_rgb = imagen_pil.convert("RGB")
    imagen_redimensionada = imagen_rgb.resize((224, 224))
    arreglo = np.array(imagen_redimensionada)

    promedio_rgb = arreglo.mean(axis=(0, 1))
    desviacion_rgb = arreglo.std(axis=(0, 1))

    brillo = promedio_rgb.mean()
    contraste = desviacion_rgb.mean()
    rojo, verde, azul = promedio_rgb

    ancho, alto = imagen_pil.size
    proporcion = ancho / alto
    canal_dominante = ["Rojo (R)", "Verde (G)", "Azul (B)"][int(np.argmax(promedio_rgb))]

    caracteristicas = {
        "Brillo promedio (0-255)": round(float(brillo), 2),
        "Contraste aproximado (std)": round(float(contraste), 2),
        "Promedio canal Rojo": round(float(rojo), 2),
        "Promedio canal Verde": round(float(verde), 2),
        "Promedio canal Azul": round(float(azul), 2),
        "Canal dominante": canal_dominante,
        "Ancho original (px)": int(ancho),
        "Alto original (px)": int(alto),
        "Proporción (ancho/alto)": round(float(proporcion), 2)
    }

    observaciones = []
    if brillo < 70:
        observaciones.append("⚠️ **Iluminación baja:** El brillo promedio es bajo (< 70); podría afectar la precisión de la CNN.")
    elif brillo > 200:
        observaciones.append("⚠️ **Sobreexposición:** El brillo es muy alto (> 200); posibles reflejos en el hardware.")
    else:
        observaciones.append("✅ **Iluminación adecuada:** Rango óptimo de luminancia para inspección visual.")

    if contraste > 65:
        observaciones.append("🔍 **Alto contraste:** Alta densidad de bordes/componentes (típico de circuitos, disipadores o teclados).")
    else:
        observaciones.append("🎨 **Contraste moderado/bajo:** Predominan superficies uniformes o fondos lisos.")

    if proporcion > 1.3:
        observaciones.append("📐 **Encuadre horizontal:** Formato panorámico.")
    elif proporcion < 0.85:
        observaciones.append("📐 **Encuadre vertical:** Formato retrato.")
    else:
        observaciones.append("📐 **Encuadre cuadrado:** Proporción cercana a 1:1 (ideal para entrada 224×224).")

    return caracteristicas, "\n\n".join(observaciones)


def responder_chat(mensaje, historial):
    texto = mensaje.get("text", "").strip() if isinstance(mensaje, dict) else str(mensaje).strip()
    archivos = mensaje.get("files", []) if isinstance(mensaje, dict) else []
    ruta_imagen = archivos[0] if archivos else None

    if not texto and not ruta_imagen:
        return "⚠️ Por favor escribe una instrucción o adjunta la fotografía de un componente de hardware."

    if not texto and ruta_imagen:
        texto = "Identifica este componente de hardware"

    resultado = bot_v2.procesar_interaccion(texto, ruta_imagen)

    detalle_tecnico = f"🧠 **Intención NLP:** `{resultado['intencion_detectada']}`"
    if resultado["clase_visual"]:
        detalle_tecnico += (
            f" | 👁️ **Visión CNN:** `{resultado['clase_visual'].upper()}` "
            f"({resultado['confianza_visual']*100:.1f}% confianza)"
        )

    return f"{detalle_tecnico}\n\n{resultado['respuesta_sistema']}"


def analizar_y_clasificar_imagen(ruta_imagen):
    if ruta_imagen is None:
        return {}, pd.DataFrame(columns=["Característica", "Valor"]), "Carga una imagen para iniciar el análisis."

    imagen_pil = Image.open(ruta_imagen)
    caracteristicas, resumen_observaciones = extraer_caracteristicas(imagen_pil)
    df_stats = pd.DataFrame(list(caracteristicas.items()), columns=["Característica", "Valor"])

    img_keras = keras.utils.load_img(ruta_imagen, target_size=(224, 224))
    arr = keras.utils.img_to_array(img_keras)
    lote = np.expand_dims(arr, axis=0)
    preds = bot_v2.modelo_img.predict(lote, verbose=0)[0]

    probabilidades = {clase.upper(): float(prob) for clase, prob in zip(bot_v2.clases_vis, preds)}

    return probabilidades, df_stats, resumen_observaciones


# gradio
with gr.Blocks(title="RetailBot v3.0") as demo:
    gr.Markdown("# 🤖 RetailBot v3.0 — Sistema Multimodal de Validación de Hardware")

    with gr.Tabs():
        with gr.Tab("💬 1. Asistente Conversacional Multimodal"):
            gr.ChatInterface(
                fn=responder_chat,
                multimodal=True,
                description=(
                    "Escribe un comando (ej. *'valida sku GPU-RTX4090-ASUS'*, *'registra 15 unidades'*) "
                    "y opcionalmente adjunta la foto de un componente."
                ),
                textbox=gr.MultimodalTextbox(
                    file_types=["image"],
                    placeholder="Escribe tu mensaje aquí o adjunta una imagen con el ícono + ...",
                    show_label=False
                )
            )

        with gr.Tab("👁️ 2. Clasificador de Imágenes y Estadísticas"):
            gr.Markdown(
                "Sube una fotografía de hardware para obtener tanto la **clasificación profunda (ResNet50)** "
                "como las **características visuales estadísticas** (brillo, contraste, dominancia RGB y proporción)."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    entrada_img = gr.Image(type="filepath", label="Fotografía del componente")
                    btn_clasificar = gr.Button("Analizar y clasificar imagen", variant="primary")
                with gr.Column(scale=1):
                    salida_prediccion = gr.Label(num_top_classes=4, label="Predicción del Modelo CNN (ResNet50)")
                    salida_observaciones = gr.Markdown(label="Diagnóstico de Calidad Visual")
                    salida_tabla_stats = gr.Dataframe(
                        headers=["Característica", "Valor"],
                        label="Características Estadísticas Extraídas",
                        interactive=False
                    )

            btn_clasificar.click(
                fn=analizar_y_clasificar_imagen,
                inputs=entrada_img,
                outputs=[salida_prediccion, salida_tabla_stats, salida_observaciones]
            )

        with gr.Tab("🏗️ 3. Decisión Tecnológica: Gradio vs. Streamlit"):
            gr.Markdown("""
            ## ¿Por qué se eligió Gradio en lugar de Streamlit para RetailBot v3.0?

            Desde la versión 2 se tomó en cuenta usar Gradio por su facilidad de uso y su adaptabilidad. En clase se exploró el uso de **Streamlit**, y se decidió mantener **Gradio** por las siguientes ventajas técnicas en entornos de Machine Learning, Google Colab y despliegue en la nube:

            ### 1. Despliegue inmediato con la propiedad `share=True`
            * **Servidor temporal integrado:** Gradio incorpora de forma nativa el parámetro `.launch(share=True)`, el cual crea automáticamente un túnel seguro hacia un servidor temporal público (`https://<id>.gradio.live`) sin requerir configuración adicional.
            * **Sin dependencias externas en Colab:** A diferencia de Streamlit —que al ejecutarse en Google Colab exige instalar y configurar herramientas de terceros como `ngrok`, `localtunnel` o `cloudflared` para exponer el puerto `8501`—, Gradio funciona con una sola línea de código directamente desde el notebook.

            ### 2. Soporte nativo para entradas multimodales en Chat
            * Gradio ofrece el componente `gr.MultimodalTextbox` acoplado a `gr.ChatInterface(multimodal=True)` (usado desde el segundo avance del proyecto), permitiendo que en una misma burbuja de conversación el usuario envíe **texto + imagen**, replicando el flujo de validación de SKU de los componentes de hardware.

            ### 3. Modelo de ejecución orientado a eventos (sin re-ejecución completa)
            * Streamlit vuelve a ejecutar todo el script de Python de arriba hacia abajo cada vez que el usuario presiona un botón o sube un archivo.
            * Gradio trabaja mediante **enlaces directos entre eventos y funciones** (`btn.click(fn=..., inputs=..., outputs=...)`), manteniendo los modelos cargados en memoria y ejecutando únicamente la función de inferencia solicitada con menor latencia.

            ### 4. Generación automática de API REST
            * Además de la interfaz web, Gradio expone automáticamente un endpoint de API JSON para cada función registrada, facilitando que en futuras iteraciones un sistema externo (como un punto de venta o ERP) consuma el clasificador.

            ---

            | Criterio Técnico | Gradio (Implementado) | Streamlit (Visto en clase) |
            | :--- | :--- | :--- |
            | **Despliegue público desde Colab** | Nativo en 1 línea (`share=True`) | Requiere túneles externos (`ngrok` / `localtunnel`) |
            | **Chat multimodal (Texto + Imagen)** | Componente nativo (`MultimodalTextbox`) | Requiere combinar componentes por separado |
            | **Ciclo de ejecución** | Basado en eventos (mantiene modelos en RAM) | Re-ejecuta todo el script en cada interacción |
            | **API REST automática** | Incluida por defecto | No incluida de forma nativa |
            """)


# google cloud
if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 8080))
    demo.launch(
        server_name="0.0.0.0",
        server_port=puerto,
        share=False
    )
