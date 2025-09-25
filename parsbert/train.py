import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset

# --- 1. Configuration ---
MODEL_NAME = "HooshvareLab/bert-base-parsbert-uncased"
OUTPUT_DIR = "./parsbert-email-classifier"
DATA_FILE = "../persian_emails.csv"  # Assumes the csv is in the parent directory


# --- 2. Custom Dataset Class ---
class EmailDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


# --- 3. Data Loading and Preparation ---
print("Loading and preparing data...")
df = pd.read_csv(DATA_FILE)

# Encode labels into integers
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['category'])
num_labels = len(label_encoder.classes_)
print(f"Found {num_labels} categories: {label_encoder.classes_}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['text'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df['label'].tolist()
)

# --- 4. Tokenizer and Datasets ---
print("Loading tokenizer and creating datasets...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
train_dataset = EmailDataset(X_train, y_train, tokenizer)
test_dataset = EmailDataset(X_test, y_test, tokenizer)

# --- 5. Model Loading ---
print(f"Loading ParsBERT model for {num_labels}-class classification...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

# --- 6. Training ---
# Define training arguments
# For a real project, you'd likely want more epochs, but 3 is good for a demo.
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy="epoch"  # Evaluate at the end of each epoch
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

print("Starting model training...")
trainer.train()
print("Training complete.")

# --- 7. Evaluation ---
print("\nEvaluating model on the test set...")
predictions = trainer.predict(test_dataset)
predicted_labels = predictions.predictions.argmax(axis=1)

print("\nClassification Report:")
print(classification_report(y_test, predicted_labels, target_names=label_encoder.classes_))

# --- 8. Save the Fine-Tuned Model ---
print(f"Saving fine-tuned model and tokenizer to {OUTPUT_DIR}...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
# Also save the label encoder for the API
import joblib

joblib.dump(label_encoder, f'{OUTPUT_DIR}/label_encoder.joblib')

print("Process finished successfully.")
