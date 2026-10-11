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

def plot_tuning_results(results_df, model_name):
    model_results = results_df[results_df["model"] == model_name]
    plt.figure()
    plt.plot(
        model_results["C"],
        model_results["train_macro_f1"],
        marker="o",
        label="Train"
    )
    plt.plot(
        model_results["C"],
        model_results["validation_macro_f1"],
        marker="o",
        label="Validation"
    )
    plt.xscale("log")
    plt.ylabel("Macro F1")
    plt.title(f"C-arvon vaikutus: {model_name}")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(
        f"outputs/tuning_results_{model_name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()