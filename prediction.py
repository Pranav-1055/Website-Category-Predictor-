import os
import torch
import requests
import pandas as pd
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, BertModel
from torch import nn
from torch.nn.functional import sigmoid

# ===============================
# DEVICE SETUP
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# LOAD LABEL COLUMNS
# ===============================
merged_csv_path = '/content/drive/MyDrive/bert_checkpoints/merged.csv'
label_cols = pd.read_csv(merged_csv_path, nrows=1).columns.difference(['text']).tolist()

# ===============================
# MODEL ARCHITECTURE (Same as Training)
# ===============================
class BertMultiLabelClassifier(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_labels=1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        x = self.dropout(pooled_output)
        logits = self.classifier(x)
        return logits

# ===============================
# LOAD TOKENIZER AND MODEL
# ===============================
model_dir = '/content/bert_multilabel_model'
tokenizer = AutoTokenizer.from_pretrained(model_dir)

model = BertMultiLabelClassifier(num_labels=len(label_cols))
model.load_state_dict(
    torch.load('/content/drive/MyDrive/bert_checkpoints/best_model.pt', map_location=device)
)
model.to(device)
model.eval()

# ===============================
# SCRAPE WEBSITE CONTENT
# ===============================
def scrape_website(url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')

    texts = []

    if soup.title:
        texts.append(soup.title.get_text(strip=True))

    for tag in ['h1', 'h2', 'p']:
        elements = soup.find_all(tag)
        texts.extend([elem.get_text(strip=True) for elem in elements])

    return " ".join(texts)

# ===============================
# PREDICTION FUNCTION
# ===============================
def predict_website_category(url, threshold=0.3, top_k=10):
    print(f"\nURL: {url}")

    try:
        text = scrape_website(url)
    except Exception as e:
        print(f"Error fetching website: {e}")
        return

    inputs = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=512,
        return_tensors="pt"
    )

    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = sigmoid(logits).cpu().numpy()[0]

    # Sort by probability
    top_indices = probs.argsort()[-top_k:][::-1]

    print("\nTop Predicted Categories:")
    for idx in top_indices:
        if probs[idx] >= threshold:
            print(f"{label_cols[idx]:<40} : {probs[idx]:.4f}")

# ===============================
# RUN EXAMPLE
# ===============================
if __name__ == "__main__":
    test_url = "https://example.com"
    predict_website_category(test_url)
