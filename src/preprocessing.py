from sklearn.model_selection import train_test_split


def convert_sentiment(star_rating):
    if star_rating <= 2:
        return "Negative"
    elif star_rating == 3:
        return "Neutral"
    else:
        return "Positive"

def preprocess_data(train_df, validation_df, test_df):
    train_df["sentiment"] = train_df["stars"].apply(convert_sentiment)
    validation_df["sentiment"] = validation_df["stars"].apply(convert_sentiment)
    test_df["sentiment"] = test_df["stars"].apply(convert_sentiment)
    

    train_sample, _ = train_test_split(
        train_df,
        train_size=60000,
        stratify=train_df["sentiment"],
        random_state=42
    )
    
    return train_sample, validation_df, test_df