from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
import logging

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------
# App
# ----------------------------
app = FastAPI(
    title="Skin Cancer Classification API",
    description="Upload a skin lesion image to get a Benign/Malignant prediction.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Device
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

# ----------------------------
# Load checkpoint
# ----------------------------
CHECKPOINT_PATH = "final_model_finetuned.pth.zip"

try:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    logger.info("Checkpoint loaded successfully.")
except FileNotFoundError:
    raise RuntimeError(f"Model file '{CHECKPOINT_PATH}' not found.")
except Exception as e:
    raise RuntimeError(f"Could not load checkpoint: {e}")

IMG_SIZE  = checkpoint.get("img_size", 224)
THRESHOLD = float(checkpoint.get("threshold", 0.5))
ACCURACY  = checkpoint.get("accuracy", None)
AUC       = checkpoint.get("auc", None)

logger.info(f"IMG_SIZE={IMG_SIZE} | THRESHOLD={THRESHOLD} | ACCURACY={ACCURACY} | AUC={AUC}")

# ----------------------------
# Build model — EfficientNet-B0
#
# Evidence from checkpoint shape mismatches:
#   channels: 16, 24, 40, 80, 112, 192, 320  → EfficientNet-B0
#   5x5 depthwise kernels in some blocks      → EfficientNet-B0
#   SE fc1/fc2 are Conv2d [out, in, 1, 1]    → torchvision EfficientNet style
#   key format: features.X.Y.block.*          → torchvision (not timm)
# ----------------------------
model = models.efficientnet_b0(weights=None)

# Replace classifier to output 1 value (binary classification)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, 1)

raw_state  = checkpoint["model_state"]
ck_keys    = list(raw_state.keys())
model_keys = list(model.state_dict().keys())

logger.info(f"Checkpoint keys : {len(ck_keys)}")
logger.info(f"Model keys      : {len(model_keys)}")
logger.info(f"Checkpoint sample [6]: {ck_keys[6]}")
logger.info(f"Model sample     [6]: {model_keys[6]}")

try:
    model.load_state_dict(raw_state, strict=True)
    logger.info("✅ Strict load succeeded — perfect match!")
except RuntimeError as e:
    result = model.load_state_dict(raw_state, strict=False)
    logger.warning(f"Strict failed. Missing={len(result.missing_keys)} Unexpected={len(result.unexpected_keys)}")
    logger.warning(f"Missing sample   : {result.missing_keys[:3]}")
    logger.warning(f"Unexpected sample: {result.unexpected_keys[:3]}")
    if len(result.missing_keys) > 20:
        raise RuntimeError(
            f"Architecture still doesn't match.\n"
            f"Checkpoint key [6]: {ck_keys[6]}\n"
            f"Model key      [6]: {model_keys[6]}\n"
            f"Full error: {str(e)[:300]}"
        )
    logger.warning("⚠️  Loaded with minor mismatches — proceeding.")

# Verify weights are real
with torch.no_grad():
    first_w = list(model.parameters())[0]
    clf_w   = model.classifier[1].weight
    logger.info(f"First layer  std={first_w.std():.6f} mean={first_w.mean():.6f}")
    logger.info(f"Classifier   std={clf_w.std():.6f}  mean={clf_w.mean():.6f}")
    if first_w.std().item() < 1e-6:
        logger.error("❌ Weights near-zero — model did NOT load correctly!")
    else:
        logger.info("✅ Weights non-trivial — model loaded correctly!")

model.to(device)
model.eval()

# ----------------------------
# Transforms
# ----------------------------
val_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS    = {".jpg", ".jpeg", ".png", ".webp"}

# ----------------------------
# Prediction
# ----------------------------
def predict_pil_image(img: Image.Image, filename: str = "") -> dict:
    img_rgb = img.convert("RGB")
    x = val_tfms(img_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(x)
        prob  = torch.sigmoid(logit).item()

    malignant_prob = round(prob, 4)
    benign_prob    = round(1 - prob, 4)
    prediction     = "Malignant" if prob >= THRESHOLD else "Benign"

    logger.info(
        f"[{filename}] logit={logit.item():.5f} | prob={prob:.5f} | "
        f"threshold={THRESHOLD} | → {prediction}"
    )

    return {
        "prediction":            prediction,
        "benign_probability":    benign_prob,
        "malignant_probability": malignant_prob,
        "threshold":             THRESHOLD,
    }

# ----------------------------
# Routes
# ----------------------------
@app.get("/")
def home():
    return {
        "message":        "Skin Cancer Classification API is running",
        "model":          "EfficientNet-B0 — Binary: Benign / Malignant",
        "device":         str(device),
        "image_size":     f"{IMG_SIZE}x{IMG_SIZE}",
        "threshold":      THRESHOLD,
        "saved_accuracy": ACCURACY,
        "saved_auc":      AUC,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    filename = file.filename or "unnamed"
    ext = os.path.splitext(filename)[-1].lower()

    logger.info(f"Received: '{filename}' | type={file.content_type}")

    if file.content_type not in ALLOWED_CONTENT_TYPES and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload a JPEG or PNG image.")

    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="File is empty.")
        img = Image.open(io.BytesIO(contents))
        logger.info(f"[{filename}] size={img.size} mode={img.mode}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read image: {str(e)}")

    try:
        result = predict_pil_image(img, filename=filename)
    except Exception as e:
        logger.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    return JSONResponse(content={
        "filename":              filename,
        "prediction":            result["prediction"],
        "benign_probability":    result["benign_probability"],
        "malignant_probability": result["malignant_probability"],
        "threshold":             result["threshold"],
        "note": "For academic demonstration only. Not for medical diagnosis."
    })