import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, f1_score

LABELS = ["Negative", "Neutral", "Positive"]

def evaluate_model(model, x, y, dataset_name="Dataset"):
    predictions = model.predict(x)

    accuracy = accuracy_score(
        y,
        predictions
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro"
    )

    report = classification_report(
        y,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )
    print(f"\n--- {dataset_name} ---")
    print(
        classification_report(
            y,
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
