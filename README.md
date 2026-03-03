# Website-Category-Predictor-

# BERT-Based Large Scale Multi-Label Text Classification

A scalable and memory-efficient BERT multi-label classification pipeline designed to handle 3444+ labels using chunk-based training and checkpoint recovery.

This project is optimized for Google Colab training with limited RAM and supports automatic resume from crashes.

---

## Project Overview

This project builds a multi-label text classification system using:

- bert-base-uncased
- PyTorch
- HuggingFace Transformers
- Macro F1 evaluation
- Google Drive checkpointing

Each sample can belong to multiple categories simultaneously.

Example:

Technology = 1  
AI = 1  
Health = 0  
Finance = 1  

---

## Problem Type

- Multi-label classification  
- 3444 output labels  
- Independent label prediction using Sigmoid activation  
- Loss Function: BCEWithLogitsLoss  

---

## Model Architecture

- Pretrained bert-base-uncased  
- Dropout layer (0.3)  
- Linear classification layer → 3444 outputs  
- Sigmoid activation (applied inside loss function)  

---

## Key Features

### 1. Chunk-Based Data Processing

Large CSV files are processed in chunks (10,000 rows at a time) to prevent RAM crashes.

### 2. Multi-Label Training

Uses BCEWithLogitsLoss for independent binary classification per label.

### 3. Gradient Checkpointing

Enabled to reduce GPU memory usage.

### 4. Automatic Resume from Crash

- Saves chunk-level checkpoint  
- Saves epoch-level checkpoint  
- Automatically resumes training from last saved state  

### 5. Best Model Saving

Stores best model based on Macro F1 score.
