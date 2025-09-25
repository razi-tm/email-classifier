# **Persian Email Classification API (ParsBERT Version)**

This project is an advanced implementation for classifying Persian emails using **ParsBERT**, a state-of-the-art transformer model pre-trained on a massive corpus of Persian text. It offers superior performance and contextual understanding compared to traditional ML models.

The project includes a fine-tuning script and a FastAPI application for serving the fine-tuned model.

## **Why ParsBERT?**

* **Contextual Understanding**: Unlike TF-IDF, ParsBERT understands the meaning of words based on their context within a sentence, leading to much higher accuracy.  
* **State-of-the-Art Performance**: Transformer models like BERT are the current standard for a wide range of NLP tasks.  
* **Transfer Learning**: We leverage the knowledge ParsBERT has already gained from a huge amount of Persian text and simply "fine-tune" it on our specific email classification task, saving significant training time and data requirements.

## **Categories**

The model classifies emails into the same four categories:

1. customer support/complaint  
2. purchase or sale request  
3. cooperation or partnership proposal  
4. spam/advertisement

## **Setup and Installation**

Training a transformer model requires more powerful libraries, including a deep learning framework like PyTorch.

### **1\. Clone the Repository and Navigate to the Folder**

git clone https://github.com/razi-tm/email-classifier/  
cd email-classifier/parsbert

### **2\. Create and Activate a Virtual Environment**

python3.11 \-m venv venv\_parsbert  
source venv\_parsbert/bin/activate

### **3\. Install Dependencies**

This version has different requirements. Install them from requirements\_parsbert.txt.

**requirements\_parsbert.txt:**

fastapi  
uvicorn\[standard\]  
pandas  
scikit-learn  
torch  
transformers  
joblib

Install the dependencies:

pip install \-r requirements\_parsbert.txt

**Note on PyTorch**: For GPU acceleration (highly recommended for training), you may need to install a specific version of PyTorch that matches your CUDA toolkit. Please see the [official PyTorch website](https://pytorch.org/) for instructions.

## **Usage**

### **Step 1: Fine-Tune the ParsBERT Model**

Run the training script. This script will download the pre-trained ParsBERT model, fine-tune it on the persian\_emails.csv dataset, and save the resulting model, tokenizer, and label encoder into the parsbert-email-classifier/ directory.

**This step is computationally intensive and may take a while, especially without a GPU.**

python train.py

### **Step 2: Run the API Server**

Once the fine-tuned model is saved, start the FastAPI server with Uvicorn.

uvicorn api:app \--reload

The server will be available at http://127.0.0.1:8000. It may take a few seconds to start as it needs to load the large ParsBERT model into memory.

### **Step 3: Test the API**

1. Open your browser to **http://127.0.0.1:8000/docs**.  
2. Expand the /classify-email-parsbert/ endpoint.  
3. Click **"Try it out"**.  
4. Enter your Persian email text in the request body:  
   {  
     "text": "ما یک شرکت پخش هستیم و علاقه‌مند به اضافه کردن محصولات شما به سبد کالایی خود می‌باشیم. لطفا شرایط اخذ نمایندگی را اعلام فرمایید."  
   }

5. Click **"Execute"**.

The API will respond with the predicted category and a confidence score, indicating how certain the model is about its prediction.

**Example Response:**

{  
  "category": "cooperation or partnership proposal",  
  "confidence": 0.9985  
}
