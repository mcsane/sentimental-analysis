# Sentiment Analysis of Amazon Product Reviews

## Overview

This project was developed as part of my Bachelor of Engineering thesis. It investigates the performance of traditional machine learning methods in three-class sentiment classification of English-language Amazon product reviews.

The project compares Logistic Regression and Linear Support Vector Classification (LinearSVC) using TF-IDF text features. It examines the effects of hyperparameter settings and training dataset size on classification performance, with particular attention to neutral sentiment classification.

## Dataset

The project uses the English subset of the [Amazon Reviews Multi dataset](https://huggingface.co/datasets/goosmanlei/amazon_reviews_multi), loaded through Hugging Face Datasets.

The original star ratings are converted into three sentiment classes:

| Star rating | Sentiment |
| --- | --- |
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

Reviews with missing text are removed. Separate training, validation and test splits are used for model development and evaluation.

## Methodology

- **Feature extraction:** TF-IDF with unigram, bigram and trigram configurations.
- **Classification:** Logistic Regression and LinearSVC.
- **Hyperparameter tuning:** 90 combinations across both models, using 150,000 training reviews. The experiments vary the regularization parameter `C`, n-gram range and maximum vocabulary size.
- **Training size experiment:** Eight training subset sizes ranging from 15,000 to 180,000 reviews, using stratified sampling.
- **Model selection:** Hyperparameters, model and training size are selected based on validation macro F1-score before final evaluation on the separate test set.
- **Error analysis:** Examination of neutral reviews incorrectly classified as negative or positive.

## Evaluation

Model performance is assessed using accuracy, macro-averaged F1-score and class-specific precision, recall and F1-score. Neutral-class metrics are also reported separately during model comparison.

The project generates CSV files for experimental results and plots for hyperparameter tuning and training dataset size. The visualization module also provides a function for plotting confusion matrices.

## Technologies

- Python
- scikit-learn
- pandas
- Matplotlib
- Hugging Face Datasets

## Project Structure

```text
.
├── main.py                 # Experiment workflow and final evaluation
├── src/
│   ├── data_loader.py      # Dataset loading
│   ├── preprocessing.py    # Data cleaning and sentiment labels
│   ├── train.py            # TF-IDF and model initialization
│   ├── evalute.py          # Model evaluation metrics
│   ├── tuning.py           # Parameter and training size experiments
│   └── visualize.py        # Result visualization
├── outputs/                # Experiment results and plots
└── README.md
```

## Installation and Usage

From the project root, install the required Python packages:

```bash
python -m pip install pandas scikit-learn matplotlib datasets
```

Ensure that the `outputs/` directory exists before running the project.

The experiment settings are defined in `main.py`. To reproduce all experiments from scratch, set:

```python
RUN_PARAMETER_EXPERIMENTS = True
RUN_TRAINING_SIZE_EXPERIMENT = True
RUN_FINAL_TEST = True
```

Run the project from the root directory:

```bash
python main.py
```

To reuse previously generated experiment results, set the first two flags to `False`. This requires the following CSV files to already exist:

- `outputs/parameter_tuning_results_150k.csv`
- `outputs/training_size_results.csv`

