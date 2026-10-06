import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

LABELS = ["Negative", "Neutral", "Positive"]
DISPLAY_LABELS = ["Negatiivinen", "Neutraali", "Positiivinen"]

def plot_class_distripution(train_df, validation_df, test_df):
    distribution = pd.DataFrame({
        "Train": train_df["sentiment"].value_counts(),
        "Validation": validation_df["sentiment"].value_counts(),
        "Test": test_df["sentiment"].value_counts()
    })
    distribution = distribution.reindex(LABELS)

    distribution.plot(kind="bar")
    plt.title("Class Distribution")
    plt.xlabel("Sentiment")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(
        "outputs/class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

def plot_confusion_matrix(y_true, predictions, model_name):
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=LABELS,
        display_labels=DISPLAY_LABELS
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(
        f"outputs/confusion_matrix_{model_name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()