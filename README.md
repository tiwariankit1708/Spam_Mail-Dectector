# 🛡️ Spam Shield — AI Mail Prediction System

A full-stack web application that classifies emails as **Spam** or **Ham** using a trained scikit-learn model, served via a FastAPI backend and a modern dark-glass UI.

---

## Project Structure

```
Spam-Mail predicition/
├── main.py                 # FastAPI app — API routes, model loading, preprocessing
├── requirements.txt        # Python dependencies
├── model/
│   ├── vectorizer.joblib   ← place your fitted vectorizer here
│   └── classifier.joblib   ← place your fitted classifier here
├── templates/
│   └── index.html          # Jinja2 HTML template (served at /)
└── static/
    └── style.css           # Premium dark glassmorphism stylesheet
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your model weights
Save your **vectorizer** and **classifier** from your training notebook:

```python
import joblib

# After training in your notebook
joblib.dump(vectorizer, "model/vectorizer.joblib")   # TfidfVectorizer or CountVectorizer
joblib.dump(clf,        "model/classifier.joblib")   # Any sklearn classifier
```

> Supported classifiers: `LogisticRegression`, `MultinomialNB`, `BernoulliNB`, `LinearSVC`, `RandomForestClassifier`, etc.

### 3. Run the server
```bash
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

---

## API Reference

### `POST /predict`
Classifies a raw email string.

**Request body (JSON):**
```json
{ "text": "Congratulations! You've won a free iPhone. Click now!" }
```

**Response:**
```json
{ "label": "Spam", "confidence": 0.9873 }
```

| Field       | Type    | Description                              |
|-------------|---------|------------------------------------------|
| `label`     | string  | `"Spam"` or `"Ham"`                      |
| `confidence`| float   | Probability of the predicted class (0–1) |

### `GET /health`
Returns `{ "status": "ok", "model_loaded": true/false }` — useful for debugging.

---

## Connecting Your Model — Integration Guide

### Option A: TF-IDF + sklearn classifier (most common)

```python
# Training time (in your notebook)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_vec, y_train)

joblib.dump(vectorizer, "model/vectorizer.joblib")
joblib.dump(clf,        "model/classifier.joblib")
```

Labels must follow `1 = Spam, 0 = Ham` (adjust the mapping in `main.py` line ~145 if yours differ).

### Option B: Bag-of-Words + Naive Bayes

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

vectorizer = CountVectorizer()
clf = MultinomialNB()
# ... fit, then joblib.dump as above
```

### Option C: SVM (LinearSVC — no predict_proba)

`LinearSVC` does not have `predict_proba`. The API gracefully falls back to `confidence = 1.0`. If you want probabilities, wrap it:

```python
from sklearn.calibration import CalibratedClassifierCV
clf = CalibratedClassifierCV(LinearSVC())
clf.fit(X_train_vec, y_train)
```

---

## Customising `preprocess_text()`

Edit the `preprocess_text(text)` function in `main.py` to **exactly mirror** your training preprocessing pipeline. Common additions:

### NLTK Lemmatization + Stopword Removal
```python
# pip install nltk
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)
```

### spaCy Pipeline
```python
# pip install spacy && python -m spacy download en_core_web_sm
import spacy
nlp = spacy.load("en_core_web_sm")

def preprocess_text(text: str) -> str:
    doc = nlp(text.lower())
    tokens = [t.lemma_ for t in doc if not t.is_stop and not t.is_punct]
    return " ".join(tokens)
```

> ⚠️ **Critical**: The preprocessing in `main.py` must be **identical** to what was used during training. Any mismatch will silently degrade accuracy.

---

## Label Mapping

If your model encodes labels differently (e.g., `"spam"/"ham"` strings or `1/0` in reverse), update the mapping in `main.py`:

```python
# Default (line ~145)
label = "Spam" if int(prediction) == 1 else "Ham"

# Example: if your model uses string labels
label = "Spam" if prediction == "spam" else "Ham"
```

---

## Optional: NLTK / spaCy downloads

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
python -m spacy download en_core_web_sm
```
