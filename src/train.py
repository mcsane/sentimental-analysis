from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

def train_model(train_df):
    x_train = train_df["review_body"]
    y_train = train_df["sentiment"]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=20000,
        ngram_range=(1, 2)
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    logistic_model = LogisticRegression(max_iter=1000)
    logistic_model.fit(x_train_tfidf, y_train)

    svc_model = LinearSVC()
    svc_model.fit(x_train_tfidf, y_train)

    models = {
        "logistic Regression": logistic_model,
        "LinearSVC": svc_model
    }
    return models, vectorizer
