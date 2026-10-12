import pandas as pd
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train import create_model, create_vectorizer
from src.evalute import evaluate_model
from src.visualize import plot_confusion_matrix
from src.tuning import run_parameter_experiments

def main():
    print("Ladataan aineisto")
    train_df, validation_df, test_df = load_data()
    print("Esikäsitellään aineisto")
    train_df, validation_df, test_df = preprocess_data(train_df, validation_df, test_df)
    print("Hyperparametrien viritys")
    experiment_results = run_parameter_experiments(train_df, validation_df)
    experiment_results.to_csv("outputs/parameter_tuning_results.csv", index=False)
    best_index = experiment_results["validation_macro_f1"].idxmax()
    best_result = experiment_results.loc[best_index]
    print("Paras tulos:")
    print(best_result)
    best_model_name = best_result["model"]
    best_c = float(best_result["C"])
    best_max_features = int(best_result["max_features"])
    best_ngram_range = best_result["ngram_range"]

    vectorizer = create_vectorizer(
        max_features=best_max_features,
        ngram_range=best_ngram_range
    )
    x_train = vectorizer.fit_transform(train_df["review_body"])
    x_validation = vectorizer.transform(validation_df["review_body"])
    model = create_model(best_model_name, best_c)
    model.fit(x_train, train_df["sentiment"])

    evaluate_model(model, x_validation, validation_df["sentiment"], dataset_name="Validation - "+best_model_name)

    x_test = vectorizer.transform(test_df["review_body"])

    test_results, predictions = (
        evaluate_model(model, x_test, test_df["sentiment"], dataset_name="Test - " + best_model_name)
    )

    plot_confusion_matrix(test_df["sentiment"], predictions, best_model_name)


    
if __name__ == "__main__":
    main()
