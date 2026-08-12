# SMS Spam Classifier

A text classification model that automatically detects whether an SMS message is **spam** or **legitimate (ham)**, built to simulate a real-world use case: a telecom provider filtering spam messages before they reach a user's inbox.

## Overview

This project applies classic NLP and machine learning techniques to the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) from Kaggle. It covers the full pipeline — text cleaning, feature extraction, model training, evaluation, and inference on new, unseen messages.

## Tech Stack

- **Python**
- **pandas** — data handling
- **NLTK** — stopword removal / text preprocessing
- **scikit-learn** — TF-IDF vectorization, model training, evaluation

## Approach

1. **Preprocessing** — lowercased text, stripped punctuation/numbers, removed stopwords
2. **Feature extraction** — TF-IDF vectorization of the cleaned message text
3. **Modeling** — trained and compared two models:
   - Multinomial Naive Bayes
   - Logistic Regression
4. **Evaluation** — compared models on accuracy, precision, recall, and F1-score
5. **Inference** — tested the final model against custom, unseen example messages, including an interactive input mode

## Why Recall Matters Here

In spam detection, **recall** (the ability to catch actual spam) is prioritized over raw accuracy. A missed spam message (false negative) is a minor inconvenience, but a false positive — a real message wrongly flagged as spam — could bury something important the user needed to see. Optimizing for recall reduces the risk of spam slipping through undetected.

## Results

| Model               | Accuracy | Precision | Recall | F1-score |
|---------------------|----------|-----------|--------|----------|
| Naive Bayes         | [fill in]| [fill in] | [fill in] | [fill in] |
| Logistic Regression | [fill in]| [fill in] | [fill in] | [fill in] |

*(Fill in your actual results after running the notebook.)*

## How to Run

1. Clone this repository
```bash
   git clone https://github.com/<your-username>/sms-spam-classifier.git
   cd sms-spam-classifier
```
2. Install dependencies
```bash
   pip install -r requirements.txt
```
3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place `spam.csv` in the project root (not included in this repo — see note below)
4. Run the notebook / script cell by cell to preprocess, train, evaluate, and test the model

## Try It Yourself

The final step lets you paste in any message and get an instant spam/ham prediction:

```python
predict_message()
# Paste your message here: "Congratulations! You've won a free prize, claim now!"
# Result: SPAM
```

## Project Structure
sms-spam-classifier/
├── sms_spam_classifier.ipynb # main notebook: preprocessing → training → evaluation → inference
├── requirements.txt
└── README.md

## Note on Dataset

The raw dataset is not included in this repository. Download it directly from the [Kaggle source](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place it in the project root before running.

## Future Improvements

- Experiment with additional models (SVM, Random Forest)
- Try word embeddings (Word2Vec, GloVe) instead of TF-IDF
- Deploy as a simple web app (Streamlit/Flask) for live demo access

## Author

**[Your Name]**
Final-year AI & Data Science student
[LinkedIn](#) · [GitHub](#)
