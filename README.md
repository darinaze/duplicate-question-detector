# 🔍 Duplicate Question Detector

A production-ready NLP system that detects whether two questions are semantically equivalent. Built with Sentence-BERT embeddings, PCA dimensionality reduction, and Logistic Regression. Deployed on AWS EC2 with a FastAPI backend and Streamlit UI.

**Live Demo:** http://34.234.83.233:8501  
**API Docs:** http://34.234.83.233:8000/docs

---

## Business Use Cases

- Detecting duplicate support tickets or customer queries
- Finding similar product names on marketplaces
- Deduplicating customer records in databases
- Grouping repeated questions in Q&A platforms

---

## Model Performance

| Model | Features | LogLoss | F1 | Accuracy |
|---|---|---|---|---|
| Baseline LogReg | TF-IDF cosine similarity | ~0.47 | ~0.71 | ~0.77 |
| LogReg + SBERT | SBERT embeddings (384) + cosine + diff + prod | ~0.41 | ~0.74 | ~0.78 |
| SBERT + aggregates | SBERT + mean/max/L2 aggregates | >0.41 | <0.74 | ~0.77 |
| SBERT + PCA (64) | SBERT → PCA(64) + diff + prod + cosine | ~0.398 | ~0.757 | ~0.80 |
| **SBERT + PCA + TF-IDF + common words** | **PCA(64) + diff + prod + TF-IDF cosine + common words** | **0.3875** | **0.7640** | **0.81** |

---

## Solution Approach

The best result was achieved by combining semantic and lexical features:

- **Sentence-BERT** (`all-MiniLM-L6-v2`) for semantic embeddings
- **PCA** (64 components) for dimensionality reduction and stability
- **TF-IDF cosine similarity** as a lexical overlap feature
- **Common word count** to reduce false positives
- **Logistic Regression** (lbfgs) as the final classifier

Key insight: semantic embeddings capture meaning well but can overestimate similarity between differently worded questions. Adding lexical features significantly reduces false positives.

---
## Project Structure

```
├── app/          # FastAPI backend
├── streamlit/    # Streamlit UI
├── models/       # Saved models
├── notebooks/    # Experiments
└── src/          # Helper modules
```

---
## API

**POST** `/predict`

Request:
```json
{
  "question1": "What is the capital of France?",
  "question2": "What is France's capital city?"
}
```

Response:
```json
{
  "is_duplicate": true,
  "probability": 0.797734
}
```

---

## Local Setup

```bash
git clone https://github.com/darinaze/duplicate-question-detection
cd duplicate-question-detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the API:
```bash
uvicorn app.main:app --reload
```

Run the UI (in a separate terminal):
```bash
streamlit run streamlit/app.py
```

---
## Testing

```bash
pytest tests/ -v
```

Tests cover:
- API health check
- Duplicate detection
- Non-duplicate detection
- Edge cases (empty strings, missing fields)

## Deployment

Deployed on **AWS EC2** (t2.micro, Free Tier):
- FastAPI served via Uvicorn on port 8000
- Streamlit UI on port 8501

---

## Tech Stack

Python · FastAPI · Streamlit · Sentence-Transformers · scikit-learn · NumPy · Pandas · AWS EC2

---

## Dataset

[Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs) — 323K train pairs, 80K test pairs.

---

## Limitations & Future Work

**Current limitations:**
- Not an end-to-end neural network — quality depends on pre-computed embeddings and handcrafted features
- May struggle when questions have the same meaning but very different vocabulary

**Future improvements:**
- Fine-tuning BERT directly on this task
- Cross-encoder architecture for deeper pair analysis
- Domain-specific adaptation
