def convert_sentiment(star_rating):
    if star_rating <= 2:
        return "Negative"
    elif star_rating == 3:
        return "Neutral"
    else:
        return "Positive"


def preprocess_data(
    train_df,
    validation_df,
    test_df
):
    train_df = train_df.dropna(subset=["review_body"]).copy()
    validation_df = validation_df.dropna(subset=["review_body"]).copy()
    test_df = test_df.dropna(subset=["review_body"]).copy()
    train_df["sentiment"] = (train_df["stars"].apply(convert_sentiment))
    validation_df["sentiment"] = (validation_df["stars"].apply(convert_sentiment))
    test_df["sentiment"] = (test_df["stars"].apply(convert_sentiment))
    return train_df,validation_df,test_df