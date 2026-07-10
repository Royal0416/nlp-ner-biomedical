# Named Entity Recognition on Biomedical Text: A Comparative Study

A comparative study of classical, neural, and embedding-based approaches to **Named Entity Recognition (NER)** on a biomedical abbreviation-detection dataset. This project benchmarks six modelling approaches across four structured experiments, exploring the trade-offs between accuracy, interpretability, and computational cost.

> MSc Data Science — Natural Language Processing coursework, University of Surrey.

---

## Overview

The task is sequence labelling: given tokenised biomedical text, tag each token with its named-entity category (e.g. abbreviations, long-forms, and outside tokens). The project systematically compares how different model families handle this problem, from a classical probabilistic sequence model through to deep learning with pre-trained word embeddings.

## Experiments

| # | Experiment | Models / Techniques |
|---|------------|---------------------|
| 1 | **Baseline models** | Conditional Random Fields (CRF), Feed-Forward Neural Network (FFNN) using POS-tag features, and Random Forest |
| 2 | **Neural sequence modelling** | Bidirectional LSTM architectures with `TimeDistributed` layers for token-level classification |
| 3 | **Pre-trained embeddings** | GloVe, Word2Vec, and FastText embeddings compared as input representations (without preprocessing) |
| 4 | **Hyperparameter optimisation** | GridSearchCV tuning and loss-function / optimiser experiments (categorical vs sparse categorical crossentropy; Adam vs SGD) |

## Key Techniques

- **Feature engineering:** TF-IDF vectorisation, POS-tag features, `DictVectorizer` for structured token features
- **Classical sequence modelling:** Conditional Random Fields via `sklearn-crfsuite`
- **Deep learning:** Bidirectional LSTM, embedding layers, dropout regularisation, early stopping (TensorFlow/Keras)
- **Pre-trained embeddings:** GloVe, Word2Vec, FastText via `gensim`
- **Model selection:** GridSearchCV, systematic loss-function and optimiser comparison
- **Evaluation:** precision, recall, F1-score per entity class via `classification_report`

## Key Findings

- **Conditional Random Fields (CRF) was the strongest performer**, achieving around **92.6% accuracy** with a macro F1-score of **0.77** across the entity categories — outperforming the neural and ensemble baselines on this dataset. As a sequence-aware probabilistic model, CRF captured token-to-token label dependencies that the other approaches handled less effectively.
- **The dominant "outside" (B-O) class was predicted very reliably** (F1 ≈ 0.95), while rarer categories such as legal/long-form entities were consistently harder, reflecting the significant class imbalance in the training data.
- **In the loss/optimiser experiment, categorical crossentropy with the Adam optimiser gave the best generalisation**, reaching ~95% validation accuracy with the lowest validation loss, outperforming SGD-based configurations.
- **Pre-trained embeddings without preprocessing underperformed** — the GloVe-based deep model reached only ~35% accuracy, illustrating that raw pre-trained vectors are not sufficient for specialised biomedical NER without task-specific adaptation.
- **Hyperparameter optimisation (GridSearchCV, 108 candidate configurations)** improved the Random Forest to ~87.75% cross-validation accuracy, though it remained below the CRF baseline for this sequential task.

> Takeaway: for this biomedical sequence-labelling problem, a well-configured classical CRF outperformed both neural and embedding-based approaches — a reminder that model complexity does not guarantee better performance, especially on smaller, imbalanced, domain-specific datasets.

## Tech Stack

`Python` · `scikit-learn` · `sklearn-crfsuite` · `TensorFlow / Keras` · `gensim` · `pandas` · `NumPy` · `matplotlib` · `seaborn` · `wordcloud`

## Repository Structure

```
nlp-ner-biomedical/
├── notebook/
│   └── ner_experiments.ipynb    # Full pipeline: all 4 experiments
├── results/                     # (generated) plots and reports
├── requirements.txt
└── README.md
```

## Dataset

This project uses the **PLOD (abbreviation detection) biomedical corpus**, a token-level sequence-labelling dataset where each token is tagged as an abbreviation (`B-AC`), a long-form span (`B-LF` / `I-LF`), or outside any entity (`B-O`). The dataset is publicly available on the [Hugging Face Hub](https://huggingface.co/datasets/surrey-nlp/PLOD-CW) / via the original [PLOD repository](https://github.com/surrey-nlp/PLOD-AbbreviationDetection).

> The notebook expects the train/validation/test splits as Parquet files. Download them from the source above and update the file paths in the first cell before running.

## Viewing the Results

**The notebook is pre-rendered — all outputs are already saved inline.** You can read the full set of results (classification reports, per-class precision/recall/F1, and training curves) directly on GitHub by opening `notebook/ner_experiments.ipynb`, without running anything yourself.

## Getting Started

### Prerequisites
- Python 3.9+
- Jupyter Notebook or JupyterLab

### Installation
```bash
git clone https://github.com/Royal0416/nlp-ner-biomedical.git
cd nlp-ner-biomedical
pip install -r requirements.txt
jupyter notebook notebook/ner_experiments.ipynb
```

> Note: the GloVe/Word2Vec/FastText experiments download pre-trained vectors via `gensim.downloader` on first run, which may take some time.

## Future Work

- Fine-tune a domain-specific transformer (e.g. BioBERT / PubMedBERT) as a modern baseline
- Address class imbalance with weighted loss or focal loss
- Add a proper CRF layer on top of the BiLSTM (BiLSTM-CRF) for the best of both approaches

## Author

**Royal Khan** — MSc Data Science, University of Surrey
Data Scientist focused on risk and investment analytics · CFA candidate
[LinkedIn](https://www.linkedin.com/in/royal-khan)

---

*Shared for portfolio and educational purposes.*
