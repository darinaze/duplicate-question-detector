from fastapi import FastAPI
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from app.model_loader import model, pca, tfidf, sbert
from app.schemas import QuestionPair, PredictionResult

app = FastAPI()

def build_features(q1: str, q2: str) -> np.ndarray:
    emb = sbert.encode([q1, q2], convert_to_numpy=True).astype("float32")
    norm = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.where(norm == 0, 1, norm)

    q1_pca = pca.transform(emb_norm[[0]])
    q2_pca = pca.transform(emb_norm[[1]])

    cos_sim = cosine_similarity(q1_pca, q2_pca)[0][0]
    abs_diff = np.abs(q1_pca - q2_pca)
    prod = q1_pca * q2_pca

    tfidf_vecs = tfidf.transform([q1, q2])
    tfidf_cos = cosine_similarity(tfidf_vecs[0], tfidf_vecs[1])[0][0]

    words1 = set(q1.lower().split())
    words2 = set(q2.lower().split())
    common_words = len(words1 & words2)

    return np.hstack([
        [[cos_sim]], abs_diff, prod, [[tfidf_cos]], [[common_words]]
    ]).astype("float32")

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResult)
def predict(pair: QuestionPair):
    features = build_features(pair.question1, pair.question2)
    prob = model.predict_proba(features)[0][1]
    return PredictionResult(
        is_duplicate=bool(prob >= 0.4),
        probability=round(float(prob), 6)
    )