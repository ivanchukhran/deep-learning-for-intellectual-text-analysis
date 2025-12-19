# Deep Learning for Intellectual Text Analysis

This repository contains implementations of 5 tasks focused on applying deep learning techniques to natural language processing problems.

## Tasks Overview

### Task 1: Sentiment Analysis
**File:** `task1_sentiment_analysis.ipynb`

Binary sentiment classification of IMDB movie reviews using a deep fully-connected neural network with PyTorch.

**Key Features:**
- Dataset: IMDB 50K movie reviews
- Architecture: Embedding + Global Average Pooling + 3 FC layers
- Metrics: Accuracy, Precision, Recall, F1-score
- Expected accuracy: ~85-90%

**Requirements:**
```bash
pip install torch pandas numpy matplotlib scikit-learn tqdm
```

---

### Task 2: Multi-class Classification
**File:** `task2_reuters_classification.ipynb`

Classification of Reuters newswires into 46 mutually exclusive topic categories.

**Key Features:**
- Dataset: Reuters newswires (1986)
- Architecture: Deep neural network with embedding layer
- Classes: 46 topics
- Metrics: Accuracy, weighted precision/recall/F1, per-class accuracy

**Requirements:**
```bash
pip install torch numpy matplotlib tensorflow scikit-learn tqdm
```
Note: TensorFlow is only used for loading the Reuters dataset

---

### Task 3: Named Entity Recognition
**File:** `task3_ner.ipynb`

Named entity recognition using bidirectional LSTM sequence model.

**Key Features:**
- Dataset: CoNLL-2003 (auto-downloaded)
- Architecture: 2-layer BiLSTM with embeddings
- Entity types: PER, LOC, ORG, MISC
- Metrics: F1-score, accuracy, per-entity precision/recall

**Requirements:**
```bash
pip install torch numpy matplotlib tqdm seqeval
```

---

### Task 4: Machine Translation
**File:** `task4_machine_translation.ipynb`

English-to-French neural machine translation using sequence-to-sequence model with attention.

**Key Features:**
- Dataset: English-French parallel corpus (auto-downloaded)
- Architecture: GRU encoder-decoder with attention mechanism
- Translation pair example: "I am cold" → "Je suis froid"
- Metrics: BLEU score, loss

**Requirements:**
```bash
pip install torch numpy matplotlib tqdm nltk
```

---

### Task 5: Text Summarization
**File:** `task5_text_summarization.ipynb`

Abstractive text summarization using pre-trained BART transformer with attention.

**Key Features:**
- Dataset: CNN/DailyMail (auto-downloaded)
- Architecture: BART (facebook/bart-large-cnn)
- Attention: Multi-head self-attention and cross-attention
- Metrics: ROUGE-1, ROUGE-2, ROUGE-L

**Requirements:**
```bash
pip install torch transformers datasets rouge-score numpy matplotlib tqdm
```

---

## Installation

### Common Requirements
```bash
pip install torch numpy matplotlib tqdm
```

### Task-Specific Requirements
Install additional packages as needed for each task (see individual task requirements above).

### CUDA Support
All notebooks automatically detect and use CUDA if available:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

---

## Usage

1. Open any notebook in Jupyter:
```bash
jupyter notebook task1_sentiment_analysis.ipynb
```

2. Run cells sequentially from top to bottom

3. Each notebook is self-contained and includes:
   - Data loading/downloading
   - Preprocessing
   - Model definition
   - Training
   - Evaluation
   - Sample predictions

---

## Dataset Information

| Task | Dataset | Size | Auto-Download |
|------|---------|------|---------------|
| Task 1 | IMDB Reviews | 50K reviews | ❌ (provided locally) |
| Task 2 | Reuters | 11K articles | ✅ (via Keras) |
| Task 3 | CoNLL-2003 | 20K sentences | ✅ (via URL) |
| Task 4 | Fra-Eng Pairs | 30K pairs | ✅ (via URL) |
| Task 5 | CNN/DailyMail | 1K articles* | ✅ (via Hugging Face) |

*Subset used for demonstration; full dataset available

---

## Model Architectures

### Task 1: Fully-Connected Network
```
Input → Embedding(128) → GlobalAvgPool → FC(256) → FC(128) → FC(1) → Sigmoid
```

### Task 2: Multi-class Classifier
```
Input → Embedding(128) → GlobalAvgPool → FC(256) → FC(128) → FC(46) → Softmax
```

### Task 3: BiLSTM
```
Input → Embedding(100) → BiLSTM(128x2, 2 layers) → FC(num_labels) → Softmax
```

### Task 4: Seq2Seq with Attention
```
Encoder: Embedding(256) → GRU(512, 2 layers)
Attention: Bahdanau-style attention mechanism
Decoder: Embedding(256) + Context → GRU(512, 2 layers) → FC(vocab_size)
```

### Task 5: BART Transformer
```
Pre-trained BART-large-cnn with encoder-decoder architecture
12 encoder layers, 12 decoder layers, 16 attention heads per layer
```

---

## Expected Results

| Task | Metric | Expected Value |
|------|--------|----------------|
| Task 1 | Test Accuracy | 85-90% |
| Task 2 | Test Accuracy | 75-80% |
| Task 3 | F1-score | 85-90% |
| Task 4 | BLEU Score | 0.15-0.25 |
| Task 5 | ROUGE-L | 0.35-0.45 |

---

## Project Structure

```
Deep Learning for Intelectual Text Analysis/
├── README.md                          # This file
├── TASK.md                           # Original task requirements
├── task1_sentiment_analysis.ipynb    # Task 1 implementation
├── task2_reuters_classification.ipynb # Task 2 implementation
├── task3_ner.ipynb                   # Task 3 implementation
├── task4_machine_translation.ipynb   # Task 4 implementation
├── task5_text_summarization.ipynb    # Task 5 implementation
└── data/                             # Data directory
    ├── imdb-dataset-of-50k-movie-reviews/
    │   └── IMDB Dataset.csv
    ├── conll2003/                    # Auto-created
    └── translation/                  # Auto-created
```

---

## Notes

- All notebooks use PyTorch as the primary deep learning framework
- CUDA/GPU acceleration is automatically used when available
- Each notebook is designed to run independently
- Code follows clean, linear structure with minimal comments
- All imports are consolidated in Cell 1 of each notebook
- Datasets are automatically downloaded when possible

---

## Validation

All tasks have been validated against their requirements in TASK.md:

✅ **Task 1:** Deep NN for sentiment analysis on IMDB dataset
✅ **Task 2:** Multi-class classification on Reuters (46 classes)
✅ **Task 3:** NER using sequence models (BiLSTM)
✅ **Task 4:** Machine translation using Seq2Seq models
✅ **Task 5:** Text summarization using Transformers with attention

---

## Author

Implementation created for Deep Learning for Intellectual Text Analysis course.

## License

Educational use only.
