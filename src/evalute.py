import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, f1_score

LABELS = ["Negative", "Neutral", "Positive"]

def evaluate_model(model, vectorizer, test_df, dataset_name="Dataset"):
    x_test = test_df["review_body"]
    y_test = test_df["sentiment"]

    x_test_tfidf = vectorizer.transform(x_test)

    predictions = model.predict(x_test_tfidf)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )
    print(f"\n--- {dataset_name} ---")
    print(
        classification_report(
            y_test,
            predictions,
            labels=LABELS,
            digits=3,
            zero_division=0
        )
    )
    results = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "neutral_precision": report["Neutral"]["precision"],
        "neutral_recall": report["Neutral"]["recall"],
        "neutral_f1": report["Neutral"]["f1-score"],
    }
    return results, predictions
