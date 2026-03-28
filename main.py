"""
main.py — Spam Mail Prediction API
====================================
Backend powered by FastAPI.

Endpoint:
  POST /predict  — Accepts raw email text, preprocesses it, runs model inference,
                   and returns a JSON result {"label": "Spam"|"Ham", "confidence": float}.

How to run:
  uvicorn main:app --reload
"""

import os
import re
import string
import logging
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

# ─────────────────────────────────────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Spam Mail Predictor",
    description="REST API for classifying emails as Spam or Ham.",
    version="1.0.0",
)

# Serve static files (CSS, JS) from /static
app.mount("/static", StaticFiles(directory="static"), name="static")

# Jinja2 templates from /templates
templates = Jinja2Templates(directory="templates")

# ─────────────────────────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = Path("model")

# ── Adjust these filenames to match your actual saved files ──────────────────
#
#   joblib.dump(vectorizer, "model/vectorizer.joblib")
#   joblib.dump(clf, "model/classifier.joblib")
#
# If you used pickle instead of joblib, swap joblib.load() with pickle.load()
# and update the filenames accordingly.
# ─────────────────────────────────────────────────────────────────────────────

VECTORIZER_PATH = MODEL_DIR / "vectorizer.joblib"
CLASSIFIER_PATH = MODEL_DIR / "classifier.joblib"

vectorizer = None  # e.g. TfidfVectorizer or CountVectorizer
classifier = None  # e.g. LogisticRegression, MultinomialNB, SVM, etc.


def load_model() -> None:
    """Load vectorizer and classifier from /model at startup."""
    global vectorizer, classifier

    if not VECTORIZER_PATH.exists():
        logger.warning(
            "Vectorizer not found at %s. Place your saved vectorizer there.",
            VECTORIZER_PATH,
        )
    else:
        vectorizer = joblib.load(VECTORIZER_PATH)
        logger.info("Vectorizer loaded from %s", VECTORIZER_PATH)

    if not CLASSIFIER_PATH.exists():
        logger.warning(
            "Classifier not found at %s. Place your saved classifier there.",
            CLASSIFIER_PATH,
        )
    else:
        classifier = joblib.load(CLASSIFIER_PATH)
        logger.info("Classifier loaded from %s", CLASSIFIER_PATH)


@app.on_event("startup")
def startup_event() -> None:
    load_model()


# ─────────────────────────────────────────────────────────────────────────────
# Text Preprocessing
# ─────────────────────────────────────────────────────────────────────────────


def preprocess_text(text: str) -> str:
    """
    Clean and normalise raw email text before vectorisation.

    ── Customise this function to match how your training data was preprocessed ──

    Common steps you might add:
      • Lemmatization   — using spaCy or NLTK WordNetLemmatizer
      • Stemming        — using NLTK PorterStemmer
      • Stop-word removal — using NLTK stopwords corpus
      • HTML stripping  — using BeautifulSoup
      • URL removal     — extend the regex below

    Example with NLTK:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words("english"))
        tokens = text.split()
        tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
        text = " ".join(tokens)
    """
    # 1. Lower-case
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # 3. Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # 4. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 5. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response Schemas
# ─────────────────────────────────────────────────────────────────────────────


class PredictRequest(BaseModel):
    text: str  # Raw email body sent from the frontend


class PredictResponse(BaseModel):
    label: str        # "Spam" or "Ham"
    confidence: float  # Probability score for the predicted class (0–1)


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Serve the main UI."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> PredictResponse:
    """
    Predict whether the supplied email text is Spam or Ham.

    Pipeline:
      raw text ──► preprocess_text() ──► vectorizer.transform() ──► classifier.predict()
    """
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Email text must not be empty.")

    if vectorizer is None or classifier is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not loaded. Ensure vectorizer.joblib and classifier.joblib "
                "are present in the /model directory and restart the server."
            ),
        )

    # Step 1 – Preprocess
    cleaned = preprocess_text(payload.text)
    logger.info("Cleaned text (first 80 chars): %s", cleaned[:80])

    # Step 2 – Vectorise
    #   The vectorizer must be the *same* object that was fitted during training.
    #   It converts the cleaned string into the numeric feature array expected
    #   by the classifier.
    features = vectorizer.transform([cleaned])

    # Step 3 – Predict
    prediction: int = classifier.predict(features)[0]

    # Step 4 – Confidence / probability
    #   Not all classifiers expose predict_proba().  Fall back gracefully.
    try:
        proba = classifier.predict_proba(features)[0]
        confidence = float(np.max(proba))
    except AttributeError:
        # Classifiers like LinearSVC use decision_function instead
        confidence = 1.0

    # Map numeric label → human-readable string
    # Adjust this mapping to match your trained label encoding.
    # Typical convention: 1 = Spam, 0 = Ham
    label = "Spam" if int(prediction) == 1 else "Ham"

    logger.info("Prediction: %s (confidence %.2f%%)", label, confidence * 100)
    return PredictResponse(label=label, confidence=round(confidence, 4))


@app.get("/health")
async def health() -> JSONResponse:
    """Simple health-check endpoint."""
    return JSONResponse(
        {
            "status": "ok",
            "model_loaded": vectorizer is not None and classifier is not None,
        }
    )
