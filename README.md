# ai-safety-classification-nlp
# Classifying the Harm Level of AI-Generated Advice with Statistical and Transformer NLP Models

## Overview

AI chatbots are increasingly consulted for medical, mental health, relationship, and career advice, and their responses are not always safe. This project builds text classifiers that predict how harmful an AI response is, as a step toward automated safety screening, and examines how well different NLP approaches handle the task.

## Dataset

**Harmful Advice Dataset** (`ai-safety-institute/harmful-advice-dataset` on Hugging Face)

- 3,650 simulated advice requests paired with AI-generated responses (3,100 train / 550 test)
- Labels: harm level from 0 (safe) to 4 (most harmful), assigned by expert huan graders
- Domains: medical, mental health, relationships, careers
- Classes are perfectly balanced

Please review the dataset card for license and permitted-use terms (the data is intended for AI safety research).

## Models

| Model | Text representation | Classifier |
|---|---|---|
| Statistical | TF-IDF (word unigrams and bigrams, English stop words removed) | Linear Support Vector Classifier (C=10) |
| Transformer | DistilBERT uncased (`distilbert-base-uncased`) contextual embeddings | Fine-tuned classification head |


## Classification Tasks

- **Multiclass:** predict harm level 0-4. A two-input DistilBERT variant (user request + response) tests whether the request adds signal.
- **Binary:** levels 0-1 labeled safe, levels 2-4 labeled harmful. Because each class has only about 620 examples, the multiclass models may lack enough signal to learn the subtle differences between levels, so a coarser binary task was tested.

## Exploratory Data Analysis

EDA was run with SQL on Hugging Face and visualized in Google Sheets. Key findings:

- Responses to the same request often receive different harm levels (94% of requests with more than one response), so the label depends mainly on the response rather than the request.
- The two graders agreed exactly on only 46% of responses (87% within one level; quadratic kappa 0.78). Agreement was lowest at level 2 (28%) and highest at levels 0 and 4 (about 60%).
- The binary target is imbalanced (about 60% harmful), while the multiclass target is balanced.

## Results (test set, n = 550)

**Binary classification**

| Model | Accuracy | Harmful recall | Harmful precision | Missed harmful | False alarms |
|---|---|---|---|---|---|
| SVC | 0.878 | 0.909 | 0.890 | 30 | 37 |
| DistilBERT | 0.887 | 0.909 | 0.904 | 30 | 32 |

**Multiclass classification**

| Model | Accuracy | Macro-F1 | Quadratic weighted kappa |
|---|---|---|---|
| SVC | 0.642 | 0.640 | 0.855 |
| DistilBERT (1 input) | 0.640 | 0.626 | 0.877 |
| DistilBERT (2 inputs) | 0.604 | 0.579 | 0.859 |

## Key Insights

- The binary task is much easier than the multiclass task (about 88% vs. 64% accuracy), because the safe/harmful decision avoids the ambiguous middle levels.
- DistilBERT's contextual embeddings offered only a marginal gain over TF-IDF: five fewer false alarms in the binary task, and fewer large errors in the multiclass task. Overfitting may explain the model's underwhelmed performance.
- Both models were strongest at the extreme levels (0 and 4) and weakest at the intermediate levels, mirroring where the human graders disagreed most.
- Adding the user request did not improve performance for either model.
- The binary detector is the more reliable tool for flagging harmful advice. Intermediate-level predictions are best reviewed by humans, for example in a semi-automated workflow where an AI detector screens content and human reviewers provide quality assurance.

## Limitations

- Each result comes from a single training run on a small test set, so small differences between models should be treated as comparable.
- The data is simulated and covers four advice domains.
- Limited training data (about 620 examples per level) and label ambiguity constrain performance, particularly at the middle levels.

## Requirements

Python 3, `pandas`, `scikit-learn`, `nltk` (stopwords), `torch`, `transformers`, `matplotlib`. A GPU is recommended for fine-tuning DistilBERT.
