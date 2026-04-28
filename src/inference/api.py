import time
from fastapi import FastAPI
from pydantic import BaseModel
from src.inference.predictor import SentimentPredictor

app = FastAPI(
    title="Sentiment Analysis API",
    description="Classify text sentiment using DistilBERT",
    version="1.0.0"
)

# Load model once when API starts
predictor = SentimentPredictor()


class TextRequest(BaseModel):
    text: str


class BatchRequest(BaseModel):
    texts: list[str]


class PredictionResponse(BaseModel):
    text:               str
    label:              str
    confidence:         float
    processing_time_ms: float


@app.get("/health")
async def health():
    """Check if API is running."""
    return {"status": "ok", "model": "distilbert-base-uncased"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TextRequest):
    """Predict sentiment for a single text."""
    start  = time.time()
    result = predictor.predict(request.text)
    elapsed = round((time.time() - start) * 1000, 2)

    return {
        "text":               request.text,
        "label":              result["label"],
        "confidence":         result["score"],
        "processing_time_ms": elapsed
    }


@app.post("/predict/batch")
async def predict_batch(request: BatchRequest):
    """Predict sentiment for multiple texts."""
    start   = time.time()
    results = predictor.predict_batch(request.texts)
    elapsed = round((time.time() - start) * 1000, 2)

    return {
        "results":            results,
        "total_time_ms":      elapsed,
        "count":              len(results)
    }