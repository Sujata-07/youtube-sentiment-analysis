import pandas as pd
from src.fetch_comments import get_youtube_comments
from src.preprocess import clean_text
from src.sentiment import get_sentiment_scores
from src.visualize import plot_sentiment_distribution

with open('credentials/api_key.txt') as f:
    API_KEY = f.read().strip()

VIDEO_ID = 'oEmD35XlsKU'
df = get_youtube_comments(API_KEY, VIDEO_ID)
df['cleaned_comment'] = df['comment'].apply(clean_text)
df = get_sentiment_scores(df)
df.to_csv('output/sentiment_results.csv', index=False)
plot_sentiment_distribution(df)
print("Analysis complete. Results saved in output folder.")
