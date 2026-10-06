from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train import train_model
from src.evalute import evaluate_model

def main():
    print("Loading data...")
    train_df, validation_df, test_df = load_data()
    print("Preprocessing data...")
    train_df, validation_df, test_df = preprocess_data(train_df, validation_df, test_df)
    print("Training model...")
    model, vectorizer = train_model(train_df)
    print("Evaluating model...")
    evaluate_model(model, vectorizer, test_df)

if __name__ == "__main__":
    main()