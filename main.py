import pandas as pd
from ast import literal_eval

from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train import create_model, create_vectorizer
from src.evalute import evaluate_model
from src.visualize import (plot_confusion_matrix,plot_training_size_results,plot_tuning_results)
from src.tuning import (run_parameter_experiments,run_training_size_experiment)


PARAMETER_RESULTS_FILE = ("outputs/parameter_tuning_results_150k.csv")
TRAINING_SIZE_RESULTS_FILE = ("outputs/training_size_results.csv")
RUN_PARAMETER_EXPERIMENTS = False
RUN_TRAINING_SIZE_EXPERIMENT = False
RUN_FINAL_TEST = True


def main():
    print("Ladataan aineisto")
    train_df, validation_df, test_df = load_data()
    print("Esikäsitellään aineisto")
    train_df, validation_df, test_df = preprocess_data(train_df,validation_df,test_df)
    full_train_df = train_df
    train_120k, _ = train_test_split(
        full_train_df,
        train_size=150000,
        stratify=full_train_df["sentiment"],
        random_state=42
    )
    if RUN_PARAMETER_EXPERIMENTS:
        print("\nAjetaan parametrikokeilu")
        experiment_results = run_parameter_experiments(train_120k,validation_df)
        experiment_results.to_csv(PARAMETER_RESULTS_FILE,index=False)
        print("Parametrikokeen tulokset tallennettu:",PARAMETER_RESULTS_FILE)
    experiment_results = pd.read_csv(PARAMETER_RESULTS_FILE)

    best_rows = experiment_results.loc[experiment_results.groupby("model")["validation_macro_f1"].idxmax()].copy()

    print("Parhaat parametriyhdistelmät:")
    print(
        best_rows[
            [
                "model",
                "C",
                "ngram_range",
                "max_features",
                "train_macro_f1",
                "validation_macro_f1"
            ]
        ]
    )

    for _, row in best_rows.iterrows():
        model_name = row["model"]
        ngram_range = literal_eval(row["ngram_range"])
        max_features = int(row["max_features"])
        plot_tuning_results(
            experiment_results,
            model_name,
            ngram_range,
            max_features
        )

    comparison_results = []

    for _, row in best_rows.iterrows():

        model_name = row["model"]
        c_value = float(row["C"])
        ngram_range = literal_eval(row["ngram_range"])
        max_features = int(row["max_features"] )

        print(
            f"\nKoulutetaan {model_name}: "
            f"C={c_value}, "
            f"ngram_range={ngram_range}, "
            f"max_features={max_features}"
        )

        vectorizer = create_vectorizer(max_features=max_features,ngram_range=ngram_range)
        x_train = vectorizer.fit_transform(train_120k["review_body"])
        x_validation = vectorizer.transform(validation_df["review_body"])
        model = create_model(model_name,c_value)
        model.fit(x_train,train_120k["sentiment"])
        results, predictions = evaluate_model(
            model,
            x_validation,
            validation_df["sentiment"],
            dataset_name=("Validation - " + model_name)
        )

        results["model"] = model_name
        results["C"] = c_value
        results["ngram_range"] = str(ngram_range)
        results["max_features"] = (max_features)

        comparison_results.append(results)

    comparison_df = pd.DataFrame(comparison_results)

    print(
        "\nMallien vertailu:"
    )

    print(
        comparison_df[
            [
                "model",
                "C",
                "ngram_range",
                "max_features",
                "accuracy",
                "macro_f1",
                "neutral_precision",
                "neutral_recall",
                "neutral_f1"
            ]
        ]
    )

    comparison_df.to_csv(
        "outputs/model_comparison_120k.csv",
        index=False
    )

    best_index = comparison_df["macro_f1"].idxmax()
    best_model_name = comparison_df.loc[best_index,"model"]
    best_params = best_rows[best_rows["model"] == best_model_name].iloc[0]
    best_c = float(best_params["C"])
    best_ngram_range = literal_eval( best_params["ngram_range"])
    best_max_features = int(best_params["max_features"])
    if RUN_TRAINING_SIZE_EXPERIMENT:

        print("Ajetaan opetusaineiston koon vertailu")

        training_size_results = (
            run_training_size_experiment(
                full_train_df,
                validation_df,
                model_name=best_model_name,
                c_value=best_c,
                ngram_range=best_ngram_range,
                max_features=best_max_features
            ))

        training_size_df = pd.DataFrame(training_size_results)
        training_size_df.to_csv(TRAINING_SIZE_RESULTS_FILE,index=False )

    else:
        training_size_df = pd.read_csv(TRAINING_SIZE_RESULTS_FILE)
        training_size_results = training_size_df.to_dict(orient="records")

    print("Opetusaineiston kokokokeen tulokset:")
    print(training_size_df)
    plot_training_size_results(training_size_results)
    best_size_index = (training_size_df["validation_macro_f1"].idxmax())
    best_train_size = int(training_size_df.loc[best_size_index,"train_size"])
    best_size_validation_f1 = (training_size_df.loc[best_size_index,"validation_macro_f1"])

    print("Paras opetusaineiston koko:",best_train_size)
    print("Validointi Macro F1:",best_size_validation_f1)
    if RUN_FINAL_TEST:

        print("Ajetaan lopullinen testi")
        final_train_df, _ = (
            train_test_split(
                full_train_df,
                train_size=best_train_size,
                stratify=full_train_df["sentiment"],
                random_state=42
            )
        )
        vectorizer = create_vectorizer(max_features=best_max_features,ngram_range=best_ngram_range)
        x_train = vectorizer.fit_transform(final_train_df["review_body"])
        x_test = vectorizer.transform(test_df["review_body"])
        model = create_model(best_model_name,best_c)
        model.fit(x_train,final_train_df["sentiment"])
        test_results, predictions = (
            evaluate_model(
                model,
                x_test,
                test_df["sentiment"],
                dataset_name=(
                    "Test - "
                    + best_model_name
                )
            )
        )
        test_results = test_df[["review_body", "sentiment"]].copy().reset_index(drop=True)
        test_results["prediction"] = predictions
        neutral_to_negative = test_results[
        (test_results["sentiment"] == "Neutral") &
        (test_results["prediction"] == "Negative")]

        neutral_to_positive = test_results[
        (test_results["sentiment"] == "Neutral") &
        (test_results["prediction"] == "Positive")]

        print("\nNeutraali -> negatiivinen:")
        for text in neutral_to_negative["review_body"].head(10):
            print("\n", text)

        print("\nNeutraali -> positiivinen:")
        for text in neutral_to_positive["review_body"].head(10):
            print("\n", text)

        print("Lopullisen mallin testitulokset:")
        print(test_results)
    else:
        print("Testiaineistoa ei käytetty.")


if __name__ == "__main__":
    main()