from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

def create_vectorizer(
    max_features = 20000,
    ngram_range = (1, 2)
):
    return TfidfVectorizer(
        lowercase=True,
        max_features=max_features,
        ngram_range=ngram_range
    )


def create_model(
        model_name,
        c_value=1.0
):
    if model_name == "Logistic Regression":
        return LogisticRegression(C=c_value, max_iter=1000)
    elif model_name == "LinearSVC":
        return LinearSVC(C=c_value, max_iter=1000)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")