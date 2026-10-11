import pandas as pd
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train import create_tfidf_features, train_logistic_regression, train_linear_svc
from src.evalute import evaluate_model
from src.visualize import plot_tuning_results, plot_confusion_matrix
from src.tuning import tune_models

def main():
    # 1. Ladataan data
    train_df, validation_df, test_df = load_data()
    # 2. Esikäsitellään data
    train_df, validation_df, test_df = preprocess_data(train_df, validation_df, test_df)
    # 3. Luokat
    y_train = train_df["sentiment"]
    y_validation = validation_df["sentiment"]
    y_test = test_df["sentiment"]
    # 4. TF-IDF ominaisuuksien luominen
    vectorizer, x_train, x_validation, x_test = create_tfidf_features(train_df, validation_df, test_df)
    # 5. C-arvojen kokeilu
    tuning_results = tune_models(
        x_train, y_train, x_validation, y_validation
    )
    print("Tuning results:")
    print(tuning_results.round(3))
    # 6. piirretään käyrät
    plot_tuning_results(tuning_results, "Logistic Regression")
    plot_tuning_results(tuning_results, "Linear SVC")
    # 7. Paras C Logistic Regressionille
    logistic_results = tuning_results[tuning_results["model"] == "Logistic Regression"]
    best_logistic_row = logistic_results.loc[logistic_results["validation_macro_f1"].idxmax()]
    best_logistic_c = best_logistic_row["C"]
    # 8. Paras C Linear SVC:lle
    svc_results = tuning_results[tuning_results["model"] == "Linear SVC"]
    best_svc_row = svc_results.loc[svc_results["validation_macro_f1"].idxmax()]
    best_svc_c = best_svc_row["C"]
    
    print(f"Paras Logistic Regression C-arvo: {best_logistic_c}")
    print(f"Paras Linear SVC C-arvo: {best_svc_c}")
    # 9. Mallien koulutus parhailla C-arvoilla
    logistic_model = train_logistic_regression(x_train, y_train, best_logistic_c)
    svc_model = train_linear_svc(x_train, y_train, best_svc_c)
    print("Evaluating model...")
    validation_results = {}
    for model_name, model in models.items():
        results, _ = evaluate_model(model, vectorizer, validation_df, dataset_name=f"Validation - {model_name}")
        validation_results[model_name] = results
    comparison = pd.DataFrame(validation_results).T
    print(comparison.round(3))
    best_model_name = comparison["macro_f1"].idxmax()
    best_model = models[best_model_name]
    print(f"Best model: {best_model}")

    test_results, predictions =(
        evaluate_model(best_model, vectorizer, test_df, dataset_name=f"Test - {best_model_name}")
    )
    y_test = test_df["sentiment"]
    plot_confusion_matrix(y_test, predictions, best_model_name)
if __name__ == "__main__":
    main()
