import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

LABELS = ["Negative", "Neutral", "Positive"]
DISPLAY_LABELS = ["Negatiivinen", "Neutraali", "Positiivinen"]


def plot_confusion_matrix(y_true, predictions, model_name):
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=LABELS,
        display_labels=DISPLAY_LABELS
    )
    plt.xlabel("Ennustettu luokka")
    plt.ylabel("Todellinen luokka")
    plt.title(f"Sekaannusmatriisi - {model_name}")
    plt.tight_layout()
    plt.savefig(
            f"outputs/confusion_matrix.png",
            dpi=300,
            bbox_inches="tight"
        )
    plt.show()

def plot_tuning_results(results_df, model_name, ngram_range, max_features):
    model_results = results_df[
    (results_df["model"] == model_name) &
        (results_df["ngram_range"].astype(str) == str(ngram_range)) &
        (results_df["max_features"] == max_features)
    ].sort_values(by="C")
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
    plt.xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    plt.xlabel("C-arvo")
    plt.ylabel("Macro F1")
    plt.title(f"C-arvon vaikutus: {model_name}")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        f"outputs/c_parameter_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    

def plot_training_size_results(
    results
):
    train_sizes = [
        result["train_size"]
        for result in results
    ]

    train_scores = [
        result["train_macro_f1"]
        for result in results
    ]

    validation_scores = [
        result["validation_macro_f1"]
        for result in results
    ]

    plt.figure()

    plt.plot(
        train_sizes,
        train_scores,
        marker="o",
        label="Train"
    )

    plt.plot(
        train_sizes,
        validation_scores,
        marker="o",
        label="Validation"
    )

    plt.xlabel(
        "Opetusaineiston koko"
    )

    plt.ylabel(
        "Macro F1"
    )

    plt.title(
        "Opetusaineiston koon vaikutus "
        "mallin suorituskykyyn"
    )

    plt.xticks(
        train_sizes,
        [
            f"{size // 1000}k"
            for size in train_sizes
        ]
    )

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        "outputs/training_size_experiment.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()