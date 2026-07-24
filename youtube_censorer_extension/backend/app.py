"""
YouTube Content Censorer Backend
Serves inference endpoints for image (YOLO11) and text (IndoBERT) classification
"""

import os
import io
import base64
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

from ultralytics import YOLO
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================================
# Setup
# ============================================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Device
DEVICE = 0 if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

# Model paths (adjust to your actual model locations)
MODEL_DIR = Path(__file__).parent.parent.parent / "models"
YOLO_MODEL_PATH = MODEL_DIR / "Model Gambar (YoloV11)" / "best.pt"
INDOBERT_MODEL_PATH = MODEL_DIR / "Model Text (IndoBERT)"

# ============================================================================
# Load Models
# ============================================================================
logger.info(f"Loading YOLO model from: {YOLO_MODEL_PATH}")
try:
    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    logger.info("✓ YOLO model loaded")
except Exception as e:
    logger.error(f"✗ Failed to load YOLO model: {e}")
    yolo_model = None

logger.info(f"Loading IndoBERT model from: {INDOBERT_MODEL_PATH}")
try:
    indobert_tokenizer = AutoTokenizer.from_pretrained(str(INDOBERT_MODEL_PATH), use_fast=True)
    indobert_model = AutoModelForSequenceClassification.from_pretrained(
        str(INDOBERT_MODEL_PATH),
        use_safetensors=True,
    )
    indobert_model.to(DEVICE)
    indobert_model.eval()
    logger.info("✓ IndoBERT model loaded")
except Exception as e:
    logger.error(f"✗ Failed to load IndoBERT model: {e}")
    indobert_model = None
    indobert_tokenizer = None

# ============================================================================
# Helper Functions
# ============================================================================

def preprocess_text(text: str) -> str:
    """Minimal preprocessing to match training."""
    if not text:
        return ""
    t = str(text).lower().strip()
    return t


@torch.inference_mode()
def classify_image(image_base64: str) -> dict:
    """
    Classify image using YOLO11.
    Input: base64-encoded image string
    Output: {"label": "vulgar"/"non_vulgar", "confidence": float, "error": str or null}
    """
    if not yolo_model:
        return {"label": None, "confidence": 0.0, "error": "YOLO model not loaded"}
    
    try:
        # Decode base64
        img_data = base64.b64decode(image_base64)
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
        
        # Inference
        results = yolo_model(img, conf=0.1, imgsz=224, device=DEVICE, verbose=False)
        
        # Parse results
        if results and len(results) > 0:
            result = results[0]
            if result.probs is not None:
                probs = result.probs.data.cpu().numpy()
                class_idx = np.argmax(probs)
                confidence = float(probs[class_idx])
                class_names = result.names
                label = class_names[class_idx]
                
                return {
                    "label": label,
                    "confidence": confidence,
                    "error": None
                }
        
        return {"label": "non_vulgar", "confidence": 0.5, "error": "No detection"}
    
    except Exception as e:
        logger.error(f"Image classification error: {e}")
        return {"label": None, "confidence": 0.0, "error": str(e)}


@torch.inference_mode()
def classify_text(text: str) -> dict:
    """
    Classify text using IndoBERT.
    Input: text string
    Output: {"label": "vulgar"/"non_vulgar", "confidence": float, "error": str or null}
    """
    if not indobert_model or not indobert_tokenizer:
        return {"label": None, "confidence": 0.0, "error": "IndoBERT model not loaded"}
    
    try:
        text = preprocess_text(text)
        if not text:
            return {"label": "non_vulgar", "confidence": 1.0, "error": None}
        
        # Tokenize
        inputs = indobert_tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=50,
            return_tensors="pt"
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        # Inference
        outputs = indobert_model(**inputs)
        logits = outputs.logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        
        class_idx = np.argmax(probs)
        confidence = float(probs[class_idx])
        label = "vulgar" if class_idx == 1 else "non_vulgar"
        
        return {
            "label": label,
            "confidence": confidence,
            "error": None
        }
    
    except Exception as e:
        logger.error(f"Text classification error: {e}")
        return {"label": None, "confidence": 0.0, "error": str(e)}


# ============================================================================
# API Endpoints
# ============================================================================

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "yolo_loaded": yolo_model is not None,
        "indobert_loaded": indobert_model is not None,
        "device": str(DEVICE)
    })


@app.route("/classify-image", methods=["POST"])
def api_classify_image():
    """
    Classify image.
    
    Expected JSON:
    {
        "image": "<base64-encoded-image>"
    }
    
    Response:
    {
        "label": "vulgar" | "non_vulgar",
        "confidence": 0.0-1.0,
        "error": null or error message
    }
    """
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "Missing 'image' in request"}), 400
        
        result = classify_image(data["image"])
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"API error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/classify-text", methods=["POST"])
def api_classify_text():
    """
    Classify text.
    
    Expected JSON:
    {
        "text": "string to classify"
    }
    
    Response:
    {
        "label": "vulgar" | "non_vulgar",
        "confidence": 0.0-1.0,
        "error": null or error message
    }
    """
    try:
        data = request.get_json()
        if not data or "text" not in data:
            return jsonify({"error": "Missing 'text' in request"}), 400
        
        result = classify_text(data["text"])
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"API error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/classify", methods=["POST"])
def api_classify_both():
    """
    Classify both image and text (combined).
    
    Expected JSON:
    {
        "image": "<base64-encoded-image>",  (optional)
        "text": "string to classify"         (optional)
    }
    
    Response:
    {
        "image": {...},
        "text": {...},
        "is_vulgar": true/false,  (true if either is vulgar)
        "reason": "image" | "text" | "both" | "none"
    }
    """
    try:
        data = request.get_json() or {}
        
        image_result = None
        text_result = None
        
        if "image" in data:
            image_result = classify_image(data["image"])
        
        if "text" in data:
            text_result = classify_text(data["text"])
        
        # Combined decision: OR logic
        is_vulgar = False
        reason = "none"
        
        if image_result and image_result.get("label") == "vulgar":
            is_vulgar = True
            reason = "image"
        
        if text_result and text_result.get("label") == "vulgar":
            is_vulgar = True
            reason = "text" if reason == "none" else "both"
        
        return jsonify({
            "image": image_result,
            "text": text_result,
            "is_vulgar": is_vulgar,
            "reason": reason
        })
    
    except Exception as e:
        logger.error(f"API error: {e}")
        return jsonify({"error": str(e)}), 500


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    logger.info("Starting YouTube Censorer Backend on http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
