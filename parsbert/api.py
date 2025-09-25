from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import joblib

# --- 1. Configuration & Model Loading ---
MODEL_DIR = "./parsbert-email-classifier"

app = FastAPI(
    title="Persian Email Classifier API (ParsBERT Version)",
    description="A high-accuracy API to classify Persian emails using a fine-tuned ParsBERT model.",
    version="2.0.0"
)

# Load the model, tokenizer, and label encoder once at startup
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    label_encoder = joblib.load(f'{MODEL_DIR}/label_encoder.joblib')
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()  # Set model to evaluation mode
    print("ParsBERT model, tokenizer, and label encoder loaded successfully.")
except Exception as e:
    tokenizer, model, label_encoder, device = None, None, None, None
    print(f"Error loading model: {e}")
    print("API will not be able to make predictions.")


# --- 2. Pydantic Models for Request and Response ---
class EmailRequest(BaseModel):
    text: str


class ClassificationResponse(BaseModel):
    category: str
    confidence: float


# --- 3. API Endpoints ---
@app.get("/")
def read_root():
    return {"status": "ParsBERT Classifier API is running"}


@app.post("/classify-email-parsbert/", response_model=ClassificationResponse)
def classify_email(request: EmailRequest):
    """
    Accepts Persian email text and returns the predicted category and confidence score.
    """
    if not all([model, tokenizer, label_encoder]):
        raise HTTPException(status_code=503, detail="Model is not available.")

    # Tokenize the input text
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    ).to(device)

    # Make prediction
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Get the predicted class and confidence
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    confidence, predicted_class_id = torch.max(probabilities, dim=1)

    predicted_label = label_encoder.inverse_transform([predicted_class_id.item()])[0]

    return ClassificationResponse(
        category=predicted_label,
        confidence=confidence.item()
    )
