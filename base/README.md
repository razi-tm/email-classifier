# **Persian Email Classification API (Scikit-learn Version)**

This project provides a complete solution for classifying Persian emails into four distinct categories using a classic machine learning approach. It includes a script for training a model and a high-performance API built with FastAPI to serve predictions.

## **Categories**

The model classifies emails into one of the following four categories:

1. customer support/complaint (پشتیبانی مشتری/شکایت)  
2. purchase or sale request (درخواست خرید یا فروش)  
3. cooperation or partnership proposal (پیشنهاد همکاری)  
4. spam/advertisement (اسپم/تبلیغات)

## **Project Structure**

.  
├── persian\_emails.csv          \# The dataset for training and evaluation  
├── train\_model.py              \# Script to train and save the classification model  
├── main.py                     \# The FastAPI application script  
├── requirements.txt            \# Project dependencies  
└── README.md                   \# This file

## **How It Works**

The project follows a standard machine learning pipeline:

1. **Text Preprocessing**: Incoming Persian text is cleaned and prepared using the hazm library. This involves:  
   * **Normalization**: Correcting character encodings (e.g., converting ي to ی).  
   * **Tokenization**: Splitting text into individual words.  
   * **Lemmatization**: Reducing words to their base or root form.  
   * **Stop Word Removal**: Removing common, non-informative words (e.g., "از", "در", "و").  
2. **Feature Extraction**: The preprocessed text is converted into numerical vectors using the **TF-IDF** (Term Frequency-Inverse Document Frequency) technique. This helps the model understand the importance of each word in the context of the entire dataset.  
3. **Model Training**: A **Logistic Regression** classifier is trained on the TF-IDF vectors. This model learns the patterns associated with each email category.  
4. **API Service**: A FastAPI server loads the trained model. It exposes an endpoint that takes new email text, applies the *exact same* preprocessing steps, and returns the predicted category in real-time.

## **Setup and Installation**

Follow these steps to get the project running on your local machine.

### **1\. Clone the Repository**

git clone \<your-repository-url\>  
cd \<your-project-folder\>

### **2\. Create and Activate a Virtual Environment**

It's highly recommended to use a virtual environment to manage project dependencies.

\# Create a virtual environment  
python \-m venv venv

\# Activate it  
\# On Windows:  
\# venv\\Scripts\\activate  
\# On macOS/Linux:  
source venv/bin/activate

### **3\. Install Dependencies**

Install all required libraries from the requirements.txt file.

pip install \-r requirements.txt

The main libraries are:

* pandas: For data handling.  
* scikit-learn: For building the machine learning model.  
* hazm: For Persian NLP preprocessing.  
* fastapi: For building the API.  
* uvicorn: For running the API server.

## **Usage**

The project has two main parts: training the model and running the API.

### **Step 1: Train the Model**

First, you need to run the training script. This will read the persian\_emails.csv file, train the classifier, and save the complete model pipeline to a file named persian\_email\_classifier\_model.joblib.

python train\_model.py

You should see output indicating the preprocessing, training, and evaluation steps, followed by a confirmation that the model was saved.

### **Step 2: Run the API Server**

Once the model file is created, start the FastAPI server using Uvicorn.

uvicorn main:app \--reload

The \--reload flag automatically restarts the server whenever you make changes to the code. The server will be running at http://127.0.0.1:8000.

### **Step 3: Test the API**

You can test the API using the interactive documentation provided by FastAPI.

1. Open your web browser and navigate to **http://127.0.0.1:8000/docs**.  
2. You will see the Swagger UI interface. Click on the /classify-persian-email/ endpoint to expand it.  
3. Click the **"Try it out"** button.  
4. In the **Request body**, enter a JSON object with your Persian email text. For example:  
   {  
     "text": "سلام، میخواستم بدونم آیا امکان ارائه مشاوره فنی قبل از خرید وجود دارد؟"  
   }

5. Click the **"Execute"** button.

The API will return a JSON response with the predicted category.

**Example Response:**

{  
  "category": "purchase or sale request"  
}

## **How to Improve the Model**

The accuracy of this model is directly tied to the quality and quantity of the data in persian\_emails.csv. To improve performance:

* **Add More Data**: Continuously add more real-world email examples to the CSV file.  
* **Balance the Dataset**: Ensure all categories have a similar number of examples.  
* **Retrain Regularly**: After updating the dataset, re-run train\_model.py to create an updated model file.