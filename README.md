<div align="center">

# 🧠 Sentiment Analysis System

### Text sentiment classification using NLP and deep learning

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗_Transformers-5.6.2-FFD21E?style=for-the-badge)](https://huggingface.co/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)

<br/>

> A production-ready sentiment analysis pipeline that classifies text as **Positive** or **Negative** using fine-tuned DistilBERT. Achieves **88.3% test accuracy** with **97–99% prediction confidence** on real-world text.

<br/>

```
[+] POSITIVE (99.43%) -- "This movie was absolutely amazing!"
[-] NEGATIVE (97.14%) -- "I hated every minute of this film."
[+] POSITIVE (99.47%) -- "The food was delicious and the service was great."
[-] NEGATIVE (98.63%) -- "Worst experience I have ever had."
```

</div>

---

## 📌 Overview

This project implements a complete **end-to-end NLP pipeline** for sentiment classification, from raw text ingestion to a deployed REST API. It leverages **transfer learning** by fine-tuning a pre-trained DistilBERT model on sentiment data, achieving high accuracy with minimal training time thanks to GPU acceleration.

The system is designed with **software engineering best practices** in mind — modular code structure, clean separation of concerns, reproducible training, and a deployable FastAPI inference server.

---

## ✨ Key Features

- **Fine-tuned DistilBERT** — leverages transfer learning for efficient, high-accuracy classification
- **GPU-accelerated training** — mixed precision (fp16) training on CUDA for 10–15× speedup
- **Early stopping** — prevents overfitting with patience-based training termination
- **REST API** — FastAPI inference endpoint for single and batch predictions
- **Modular architecture** — clean separation of data, model, training, and inference layers
- **Production-ready** — complete with tokenization pipeline, DataLoaders, and model checkpointing

---

## 📊 Results

| Metric | Score |
|---|---|
| **Train Accuracy** | 97.04% |
| **Validation Accuracy** | 89.45% |
| **Test Accuracy** | 88.30% |
| **Test F1 Score (Macro)** | 88.30% |
| **Prediction Confidence** | 97–99% |

### Classification Report

```
              precision    recall  f1-score   support

    Negative       0.89      0.87      0.88       217
    Positive       0.88      0.89      0.88       219

    accuracy                           0.88       436
   macro avg       0.88      0.88      0.88       436
weighted avg       0.88      0.88      0.88       436
```

---

## 🏗️ Project Structure

```
sentiment-analysis-system/
│
├── 📂 data/
│   ├── raw/                    # Raw downloaded datasets
│   └── processed/              # Tokenized train/val/test CSVs
│
├── 📂 models/
│   ├── checkpoints/best/       # Saved best model checkpoint
│   └── configs/                # Model configuration files
│
├── 📂 src/
│   ├── data/
│   │   ├── dataset.py          # PyTorch Dataset class
│   │   └── preprocessing.py    # Data loading & preparation
│   │
│   ├── models/
│   │   ├── sentiment_model.py  # Model loader & parameter counter
│   │   └── trainer.py          # Training & evaluation loops
│   │
│   └── inference/
│       ├── predictor.py        # Single & batch prediction class
│       └── api.py              # FastAPI REST endpoint
│
├── 📂 tests/                   # Unit tests
├── 📂 notebooks/               # EDA and experiment notebooks
│
├── train.py                    # Main training entry point
├── predict.py                  # Quick inference script
└── requirements.txt
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- NVIDIA GPU with CUDA 12.1 (recommended) or CPU

### Installation

```bash
# Clone the repository
git clone https://github.com/iamAlizain/sentiment-analysis-system.git
cd sentiment-analysis-system

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

# Install PyTorch with CUDA (RTX GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install transformers scikit-learn pandas numpy matplotlib seaborn fastapi uvicorn tqdm
```

### Train the Model

```bash
python train.py
```

Training will automatically:
1. Download the SST-2 sentiment dataset
2. Tokenize and prepare train/val/test splits
3. Fine-tune DistilBERT with early stopping
4. Save the best checkpoint to `models/checkpoints/best/`
5. Print final evaluation metrics on the test set

### Run Predictions

```bash
python predict.py
```

Output:
```
[+] POSITIVE (99.43%) -- This movie was absolutely amazing!
[-] NEGATIVE (97.14%) -- I hated every minute of this film.
[+] POSITIVE (99.47%) -- The food was delicious and the service was great.
```

### Start the API Server

```bash
uvicorn src.inference.api:app --reload --port 8000
```

Test the API:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "This is absolutely incredible!"}'
```

Response:
```json
{
  "text": "This is absolutely incredible!",
  "label": "POSITIVE",
  "confidence": 0.9943,
  "processing_time_ms": 18.4
}
```

---

## 🔧 Model Architecture

```
Input Text
    ↓
Tokenization (DistilBERT WordPiece, max_length=128)
    ↓
DistilBERT Encoder (6 layers, 12 attention heads, 768 hidden dim)
    ↓
[CLS] Token Embedding
    ↓
Dropout (0.1)
    ↓
Linear Classification Head (768 → 2)
    ↓
Softmax → {NEGATIVE, POSITIVE}
```

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Model | `distilbert-base-uncased` |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epochs | 3 (early stopping) |
| Warmup Ratio | 10% |
| Weight Decay | 0.01 |
| Gradient Clipping | 1.0 |
| Mixed Precision | fp16 (CUDA) |

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| Deep Learning | PyTorch 2.5.1 + CUDA 12.1 |
| NLP Framework | Hugging Face Transformers 5.6.2 |
| Model | DistilBERT (distilbert-base-uncased) |
| API | FastAPI + Uvicorn |
| Evaluation | scikit-learn (F1, accuracy, confusion matrix) |
| Data | Pandas, NumPy |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |

---

## 💡 Usage Examples

### Python API

```python
from src.inference.predictor import SentimentPredictor

# Load model
predictor = SentimentPredictor('models/checkpoints/best')

# Single prediction
result = predictor.predict("The customer support was outstanding!")
print(result)
# {'label': 'POSITIVE', 'score': 0.9952, 'all_scores': {'NEGATIVE': 0.0048, 'POSITIVE': 0.9952}}

# Batch prediction
texts = ["Amazing product!", "Completely useless.", "Works as expected."]
results = predictor.predict_batch(texts)
```

### REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/predict` | Single text prediction |
| `POST` | `/predict/batch` | Batch text prediction |

---

## 📈 Training Insights

- **Transfer learning efficiency** — fine-tuning a pre-trained DistilBERT required only 3 epochs to converge, compared to training from scratch which would need 50+ epochs
- **GPU utilisation** — RTX 4050 with fp16 mixed precision reduced training time by ~60% vs CPU
- **Early stopping** — validation F1 plateaued after epoch 2, preventing overfitting on the training set
- **High confidence** — the model outputs 97–99% confidence on clear positive/negative text, showing strong decision boundaries learned from pre-training

---

## 🔮 Future Improvements

- [ ] Add neutral class for 3-way classification
- [ ] Fine-tune on domain-specific data (product reviews, tweets, medical)
- [ ] Add model explainability with SHAP/LIME attention visualisation
- [ ] Deploy to cloud (AWS Lambda / Hugging Face Spaces)
- [ ] Add Dockerfile for containerised deployment
- [ ] Implement A/B testing between BERT and RoBERTa variants
- [ ] Add Weights & Biases experiment tracking

---

## 📖 References

- [DistilBERT: Smaller, Faster, Cheaper](https://arxiv.org/abs/1910.01108) — Sanh et al., 2019
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) — Devlin et al., 2018
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [SST-2 Stanford Sentiment Treebank](https://nlp.stanford.edu/sentiment/)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -m 'feat: add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

---

<div align="center">

**Built with ❤️ using Python, PyTorch & Hugging Face**

⭐ Star this repo if you found it helpful!

[github.com/iamAlizain/sentiment-analysis-system](https://github.com/iamAlizain/sentiment-analysis-system)
<br>
Email: alizain15@live.com
<br>
LinkedIn: https://www.linkedin.com/in/ali-zain-501992128/
</div>
