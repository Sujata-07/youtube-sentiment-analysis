from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
nltk.download('vader_lexicon')
import pandas as pd


sia = SentimentIntensityAnalyzer()

def get_sentiment_scores(df):
    if 'cleaned_comment' not in df.columns:
        raise ValueError("DataFrame missing 'cleaned_comment' column.")

    sentiments = df['cleaned_comment'].apply(sia.polarity_scores).tolist()

    if not sentiments:
        raise ValueError("No sentiment scores generated. Check input data.")

    sentiment_df = pd.DataFrame(sentiments)
    df = pd.concat([df, sentiment_df], axis=1)
    df['label'] = df['compound'].apply(lambda x: 'Positive' if x > 0 else 'Negative' if x < 0 else 'Neutral')
    return df

    
    