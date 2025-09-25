import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib


# 1. Load Data
df = pd.read_csv('../persian_emails.csv')   # Assumes the csv is in the parent directory

# Define categories
categories = [
    'customer support/complaint',
    'purchase or sale request',
    'cooperation or partnership proposal',
    'spam/advertisement'
]

# Check if all categories are present in the data
print("Data distribution:\n", df['category'].value_counts())

# 2. Define Features (X) and Target (y)
X = df['text']
y = df['category']

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Create a model pipeline
# The pipeline will first convert text to numerical vectors, then apply the classifier.
model_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('classifier', LogisticRegression(random_state=42, multi_class='ovr')) # 'ovr' for one-vs-rest
])

# 5. Train the model
print("\nTraining model...")
model_pipeline.fit(X_train, y_train)
print("Training complete.")

# 6. Evaluate the model
print("\nEvaluating model performance on the test set...")
y_pred = model_pipeline.predict(X_test)
print(classification_report(y_test, y_pred, target_names=categories))

# 7. Save the trained model pipeline
model_filename = 'email_classifier_model.joblib'
joblib.dump(model_pipeline, model_filename)
print(f"Model saved as {model_filename}")

