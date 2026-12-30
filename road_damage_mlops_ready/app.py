
from pathlib import Path
from io import BytesIO

import numpy as np
import onnxruntime as ort

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "artifacts"
    / "extracted"
    / "models"
    / "efficientnet_b0.onnx"
)

CLASS_NAMES = [
    "Alligator_Crack",
    "Longitudinal_Crack",
    "Other_Surface_Damage",
    "Transverse_Crack"
]

IMAGE_SIZE = (224, 224)

app = FastAPI(
    title="Road Damage Classification API",
    description="AI-based road damage classification using EfficientNet-B0",
    version="1.0.0"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

session = None

try:
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )
    print("ONNX MODEL LOADED SUCCESSFULLY")

except Exception as e:
    print("MODEL LOADING ERROR:", str(e))


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image_bytes):

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image = image.resize(IMAGE_SIZE)

        image_array = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        image_array = (image_array - mean) / std

        image_array = np.transpose(
            image_array, (2, 0, 1)
        )

        image_array = np.expand_dims(
            image_array, axis=0
        )

        return image_array.astype(np.float32)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Please upload a valid image."
        )


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_image(image_bytes):

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    input_data = preprocess_image(image_bytes)

    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {input_name: input_data}
    )

    logits = outputs[0][0]

    probabilities = np.exp(
        logits - np.max(logits)
    )

    probabilities = probabilities / np.sum(probabilities)

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": round(
            float(probabilities[predicted_index]), 4
        ),
        "class_probabilities": {
            CLASS_NAMES[i]: round(float(probabilities[i]), 4)
            for i in range(len(CLASS_NAMES))
        }
    }


# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy" if session is not None else "unhealthy",
        "model_loaded": session is not None
    }


# --------------------------------------------------
# SINGLE IMAGE PREDICTION
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    result = predict_image(image_bytes)

    return {
        "filename": file.filename,
        **result
    }


# --------------------------------------------------
# BATCH IMAGE PREDICTION
# --------------------------------------------------

@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...)):

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one image."
        )

    results = []

    for file in files:

        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is not an image."
            )

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is empty."
            )

        prediction = predict_image(image_bytes)

        results.append({
            "filename": file.filename,
            **prediction
        })

    return {
        "total_images": len(results),
        "predictions": results
    }


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

@app.get("/model-info")
def model_info():

    return {
        "model_name": "EfficientNet-B0",
        "framework": "PyTorch exported to ONNX",
        "dataset": "RDD2022 India",
        "number_of_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "input_size": "224x224",
        "inference_provider": "CPUExecutionProvider",
        "model_file_exists": MODEL_PATH.exists()
    }
