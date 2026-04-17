from pydantic import BaseModel

class QuestionPair(BaseModel):
    question1: str
    question2: str

class PredictionResult(BaseModel):
    is_duplicate: bool
    probability: float