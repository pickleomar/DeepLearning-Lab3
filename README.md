# LAB 3 : Natural language process with Sequence Models.
# Part 1 - Classification Task

## Objective

Build an Arabic text classification pipeline to predict the relevance of a text to a selected topic using four recurrent neural network architectures: RNN, Bidirectional RNN, GRU and LSTM.

## 1. Dataset Collection

**Notebook:** [arabic-text-relevance.ipynb](arabic-text-relevance.ipynb)

The selected topic is **قضية أستاذة الطاكوس بإقليم النواصر**.

Arabic articles were collected from eight news websites using Requests and BeautifulSoup. After extracting article content, removing irrelevant elements and eliminating duplicates, a dataset of 50 Arabic paragraphs was obtained.

Relevance scores between 0 and 10 were assigned using the `intfloat/multilingual-e5-small` embedding model, cosine similarity and reference-based score calibration.

The resulting dataset is stored in `arabic_dataset.csv` with two columns:

| Column | Description |
|---|---|
| Text | Original Arabic text |
| Score | Relevance score between 0 and 10 |

## 2. NLP Preprocessing

**Notebook:** [arabic-nlp-models.ipynb](arabic-nlp-models.ipynb)

The preprocessing pipeline includes:

- Arabic text normalization
- Tokenization
- Stop-word removal using NLTK
- Stemming using ISRIStemmer
- Lemmatization using Stanza
- Relevance score discretization
- Vocabulary construction
- Integer encoding and sequence padding

Lemmatized tokens were selected as the input representation for model training.

The relevance scores were divided into three classes:

| Class | Score interval | Samples |
|---|---|---:|
| Low | [0, 6) | 5 |
| Medium | [6, 8) | 14 |
| High | [8, 10] | 31 |

The dataset was split using stratified sampling into 60% training, 20% validation and 20% testing.

## 3. Model Training and Hyperparameter Tuning

Four architectures were implemented using PyTorch:

- Recurrent Neural Network (RNN)
- Bidirectional RNN (BiRNN)
- Gated Recurrent Unit (GRU)
- Long Short-Term Memory (LSTM)

The models were trained using the Adam optimizer and weighted cross-entropy loss to account for class imbalance.

Hyperparameter tuning was performed through grid search over embedding dimensions, hidden dimensions and learning rates, resulting in 32 training experiments.

| Hyperparameter | Tested values |
|---|---|
| Embedding dimension | 32, 64 |
| Hidden dimension | 32, 64 |
| Learning rate | 0.001, 0.003 |
| Epochs | 30 |
| Batch size | 8 |

### Validation Results

| Model | Baseline F1 | Tuned F1 |
|---|---:|---:|
| RNN | 0.3926 | 0.5889 |
| BiRNN | 0.4101 | 0.4333 |
| GRU | 0.6667 | 0.6667 |
| LSTM | 0.3175 | **0.7231** |

## 4. Model Evaluation

The four tuned models were evaluated on the test set using accuracy, macro precision, macro recall, macro F1-score, Mean Absolute Error (MAE), BLEU-1 and confusion matrices.

| Model | Accuracy | Precision | Recall | F1 | MAE | BLEU-1 |
|---|---:|---:|---:|---:|---:|---:|
| RNN | 0.30 | 0.1667 | 0.1667 | 0.1667 | 1.00 | 0.30 |
| BiRNN | 0.60 | 0.3750 | 0.3889 | 0.3714 | 0.50 | 0.60 |
| GRU | 0.60 | 0.3750 | 0.3889 | 0.3714 | 0.50 | 0.60 |
| LSTM | 0.50 | 0.1852 | 0.2778 | 0.2222 | 0.60 | 0.50 |

## Conclusion

LSTM achieved the highest validation F1-score after hyperparameter tuning, while BiRNN and GRU achieved the best test performance.

The results are limited by the small dataset size, class imbalance, automatically generated relevance labels and potential overlap between paragraphs originating from the same article. A larger and more balanced dataset with article-level splitting would provide more reliable results.

BLEU-1 was included as required by the exercise, although it is equivalent to accuracy when evaluating single-token classification outputs.

## Technologies Used

Python, BeautifulSoup, Requests, Pandas, NumPy, NLTK, Stanza, Sentence Transformers, Scikit-learn, PyTorch and Matplotlib.
