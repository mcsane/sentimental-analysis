import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

def evaluate_model(model, vectorizer, test_df):
    x_test = test_df["review_body"]
    y_test = test_df["sentiment"]

    x_test_tfidf = vectorizer.transform(x_test)

    predictions = model.predict(x_test_tfidf)

    accuracy = accuracy_score(
        y_test,
        predictions
    )
    print(f"Accuracy: {accuracy}")

    print("Classification Report:")
    print(
        classification_report(y_test, predictions, digits=3)
    )
    ConfusionMatrixDisplay.from_predictions(
        y_test, 
        predictions,
        labels=["Negative", "Neutral", "Positive"],
    )
    plt.title("Confusion Matrix")
    plt.show()