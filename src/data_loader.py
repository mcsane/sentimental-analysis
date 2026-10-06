from datasets import load_dataset

def load_data():
    dataset = load_dataset(
        "goosmanlei/amazon_reviews_multi",
        "en"
    )
    train_df = dataset["train"].to_pandas()
    validation_df = dataset["validation"].to_pandas()
    test_df = dataset["test"].to_pandas()
    return train_df, validation_df, test_df