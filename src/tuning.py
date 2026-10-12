import pandas as pd
from sklearn.metrics import f1_score
from src.train import create_vectorizer, create_model

def run_parameter_experiments(train_df, validation_df):

    c_values = [0.01, 0.1, 1, 10, 100]

    ngram_ranges = [(1, 1), (1, 2), (1, 3)]

    max_features_values = [10000, 20000, 40000]

    model_names = ["Logistic Regression", "LinearSVC"]

    x_train_text = train_df["review_body"]
    y_train = train_df["sentiment"]
    x_validation_text = validation_df["review_body"]
    y_validation = validation_df["sentiment"]

    results = []

    for ngram_range in ngram_ranges:
        for max_features in max_features_values:

            print(f"Running experiments for ngram_range={ngram_range}, max_features={max_features}")

            vectorizer = create_vectorizer(max_features=max_features, ngram_range=ngram_range)
            x_train = vectorizer.fit_transform(x_train_text)

            x_validation = vectorizer.transform(x_validation_text)

            for model_name in model_names:
                for c_value in c_values:
                    print(f"Training {model_name} with C={c_value}")

                    model = create_model(model_name, c_value=c_value)
                    model.fit(x_train, y_train)

                    train_predictions = model.predict(x_train)

                    validation_predictions = model.predict(x_validation)

                    train_macro_f1 = f1_score(y_train, train_predictions, average="macro")
                    validation_macro_f1 = f1_score(y_validation, validation_predictions, average="macro")

                    results.append({
                        "model": model_name,
                        "C": c_value,
                        "ngram_range": ngram_range,
                        "max_features": max_features,
                        "train_macro_f1": train_macro_f1,
                        "validation_macro_f1": validation_macro_f1
                    })

    return pd.DataFrame(results)

            

