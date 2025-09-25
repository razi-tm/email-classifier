from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# 1. Initialize the FastAPI app
app = FastAPI(
    title="Email Classifier API",
    description="A simple API to classify email text into one of four categories.",
    version="1.0.0"
)

# 2. Load the trained model
# This is loaded once when the application starts.
try:
    model = joblib.load('email_classifier_model.joblib')
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Model file not found. Please run train_model.py first.")
    model = None

# 3. Define the request body model using Pydantic
class EmailRequest(BaseModel):
    text: str

# 4. Define the response body model
class ClassificationResponse(BaseModel):
    category: str

# 5. Create a root endpoint for a simple health check
@app.get("/")
def read_root():
    return {"status": "API is running"}

# 6. Define the prediction endpoint
@app.post("/classify-email/", response_model=ClassificationResponse)
def classify_email(request: EmailRequest):
    """
    Accepts an email text and returns the predicted category.
    """
    if model is None:
        return {"error": "Model not loaded. Cannot perform classification."}
    
    # The model expects a list or iterable of texts
    email_text = [request.text]
    
    # Predict the category
    prediction = model.predict(email_text)
    
    # Return the prediction
    # The result of predict() is a numpy array, so we get the first element.
    return ClassificationResponse(category=prediction[0])

