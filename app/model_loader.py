import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import joblib
from sentence_transformers import SentenceTransformer

model = joblib.load("artifacts/logistic_regression_final.joblib")
pca = joblib.load("artifacts/pca_bert_64.joblib")
tfidf = joblib.load("artifacts/tfidf_vectorizer.joblib")
sbert = SentenceTransformer("all-MiniLM-L6-v2")