from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def train_model(train_df):
    x_train = train_df["review_body"]
    y_train = train_df["sentiment"]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=20000,
        ngram_range=(1, 2)
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(x_train_tfidf, y_train)
    return model, vectorizer
