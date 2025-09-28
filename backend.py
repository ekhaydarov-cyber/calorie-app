from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import tensorflow as tf
import numpy as np

app = FastAPI()

# CORS für Frontend erlauben
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dummy-Kalorien für ein paar Lebensmittel
FOOD_CALORIES = {
    "apple": 52,
    "banana": 96,
    "burger": 354,
    "pizza": 285,
    "salad": 33,
}

# Vortrainiertes Modell laden (MobileNetV2)
MODEL = tf.keras.applications.MobileNetV2(weights='imagenet')

@app.post("/estimate")
async def estimate(image: UploadFile = File(...)):
    # Bild einlesen
    contents = await image.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img = img.resize((224, 224))

    # Für Modell vorbereiten
    x = tf.keras.preprocessing.image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    # Vorhersage
    preds = MODEL.predict(x)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=1)
    label = decoded[0][0][1].lower()

    # Kalorien-Schätzung aus Dummy-Liste oder default
    calories = FOOD_CALORIES.get(label, 100)  # Default 100 kcal

    return {
        "message": f"Bild '{image.filename}' erkannt als '{label}'",
        "calories": calories
    }

