"""
lab2/app.py
───────────────────────────────────────────────────────────────────────────────
Flask REST API for image classification using the trained CustomCNN model.

Endpoints:
  GET  /           -> returns index.html (user interface)
  POST /predict    -> accepts an image, returns class prediction in JSON format

Run:
  cd lab2
  python app.py
  # Server running at: http://localhost:5001
───────────────────────────────────────────────────────────────────────────────
"""

import io
import os
import json

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Flask App Initialization
# static_folder="." allows the server to serve files from the current directory,
# making index.html available at http://localhost:5001/
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)  # Allow cross-origin requests

# CustomCNN Architecture Definition
# This class must match the one used to train the model in the Notebook.
# If the architecture differs, the weights will not load correctly.

class CustomCNN(nn.Module):
    """
    The same CNN model as in the Notebook.
    Required for recreating the model from the model.pth file.
    """
    def __init__(self, num_classes: int = 3):
        super().__init__()

        # Blocks identical to training
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.classifier(x)


# Load Model into Memory
# The model is loaded ONCE when the server starts (not per request).
# This ensures fast response times.

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pth")

# Select device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint (weights + metadata)
print(f"[API] Loading model from: {MODEL_PATH}")
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

CLASSES     = checkpoint["classes"]      # ["Cat", "Dog", "Car"]
NUM_CLASSES = checkpoint["num_classes"]  # 3

# Instantiate the model and load weights
model = CustomCNN(num_classes=NUM_CLASSES).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()  

print(f"[API] Model loaded. Classes: {CLASSES}. Device: {DEVICE}")

# Image Preprocessing Transformations
# NO augmentations are applied during inference - only resize and normalization.
# Normalization values must match those used during training.

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),   # resize to model input size
    transforms.ToTensor(),           # HxWxC → CxHxW, values [0, 1]
    transforms.Normalize(MEAN, STD), # normalize as in training
])


def predict_image(img: Image.Image) -> dict:
    """
    Performs classification for a single image.

    Args:
        img: PIL Image object (any size / color space)

    Returns:
        Dictionary containing:
          class      - predicted class name
          confidence - probability [0, 1]
          all_scores - probabilities for all classes
    """
    # Convert to RGB (3 channels), even if uploaded image is RGBA or grayscale
    img_rgb = img.convert("RGB")

    # Apply transformation and add batch dimension: [C,H,W] -> [1,C,H,W]
    tensor = preprocess(img_rgb).unsqueeze(0).to(DEVICE)

    # Perform prediction without computing gradients
    with torch.no_grad():
        logits = model(tensor)               # raw network outputs
        probs  = torch.softmax(logits, dim=1) # logits -> probabilities (sum=1)

    # Find the class with the highest probability
    confidence, pred_idx = probs.max(1)
    pred_class = CLASSES[pred_idx.item()]

    # Prepare probabilities of all classes for JSON format
    all_scores = {
        cls: round(probs[0, i].item(), 4)
        for i, cls in enumerate(CLASSES)
    }

    return {
        "class":      pred_class,
        "confidence": round(confidence.item(), 4),
        "all_scores": all_scores,
    }


# Routes 

@app.route("/")
def index():
    """
    Main page: returns the index.html user interface.
    The file must be in the same directory as app.py.
    """
    return send_from_directory(os.path.dirname(__file__), "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict - classifies an uploaded image.

    Request:
        Content-Type: multipart/form-data
        Field: file (image file: jpg, png, webp, bmp)

    """
    # Check if a file is present in the request
    if "file" not in request.files:
        return jsonify({"error": "No 'file' field found in request. "
                                  "Use multipart/form-data with a 'file' field."}), 400

    file_obj = request.files["file"]

    # Check if a file was actually selected (empty filename)
    if file_obj.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Validate file extension
    allowed_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tiff"}
    ext = os.path.splitext(file_obj.filename)[1].lower()
    if ext not in allowed_exts:
        return jsonify({"error": f"Unsupported file type '{ext}'. "
                                  f"Allowed: {', '.join(allowed_exts)}"}), 400

    try:
        # Read the image from memory (no disk operations)
        img_bytes = file_obj.read()
        img = Image.open(io.BytesIO(img_bytes))

        # Perform classification
        result = predict_image(img)

        # Return JSON response
        return jsonify(result), 200

    except Exception as exc:
        # Catch all errors and return an informative message
        return jsonify({"error": f"Error processing image: {str(exc)}"}), 500


@app.route("/classes", methods=["GET"])
def get_classes():
    """
    GET /classes - returns the list of model classes.
    Used for dynamically updating the user interface.
    """
    return jsonify({"classes": CLASSES}), 200


@app.route("/health", methods=["GET"])
def health():
    """
    GET /health - simple server health check.
    Useful for automated monitoring.
    """
    return jsonify({
        "status": "ok",
        "model":  "CustomCNN",
        "classes": CLASSES,
        "device": str(DEVICE),
    }), 200


#  6. Start Server
if __name__ == "__main__":
    print("=" * 60)
    print(" Lab 2 - Image Classification REST API")
    print("=" * 60)
    print(f" Model    : {MODEL_PATH}")
    print(f" Classes  : {CLASSES}")
    print(f" Device   : {DEVICE}")
    print(f" Address  : http://localhost:5001")
    print("=" * 60)
    # debug=False is important for production; host="0.0.0.0" allows network access
    app.run(host="0.0.0.0", port=5001, debug=False)
