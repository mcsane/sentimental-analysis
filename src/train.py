from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

def create_tfidf_features(train_df, validation_df,test_df):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=20000,
        ngram_range=(1, 2)
        )
    x_train = vectorizer.fit_transform(train_df["review_body"])
    x_validation = vectorizer.transform(validation_df["review_body"])
    x_test = vectorizer.transform(test_df["review_body"])
    return vectorizer, x_train, x_validation, x_test

def train_logistic_regression(x_train, y_train, c_value):
    model = LogisticRegression(C=c_value, max_iter=1000)
    model.fit(x_train, y_train)
    return model

def train_linear_svc(x_train, y_train, c_value):
    model = LinearSVC(C=c_value)
    model.fit(x_train, y_train)
    return model