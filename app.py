import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import streamlit as st
import pandas as pd

from src.fetch_comments import get_youtube_comments
from src.preprocess import clean_text
from src.sentiment import get_sentiment_scores
from src.visualize import plot_sentiment_distribution

from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="YouTube Sentiment Analyzer", layout="centered")

# Load API key
API_KEY_PATH = "credentials/api_key.txt"
if not os.path.exists(API_KEY_PATH):
    st.error("API key not found. Please add your YouTube API key to `credentials/api_key.txt`")
    st.stop()

with open(API_KEY_PATH) as f:
    API_KEY = f.read().strip()

# App UI
st.title("🎬 YouTube Comment Sentiment Analysis")
video_id = st.text_input("Enter YouTube Video ID (e.g., `oEmD35XlsKU`)")

if st.button("Analyze Comments"):
    if not video_id:
        st.warning("Please enter a valid YouTube video ID.")
    else:
        try:
            with st.spinner("Fetching comments from YouTube..."):
                df = get_youtube_comments(API_KEY, video_id, max_results=100)
                df['cleaned_comment'] = df['comment'].apply(clean_text)
                df = get_sentiment_scores(df)
                plot_sentiment_distribution(df)  # Generate and save plots

            st.success("Comments analyzed successfully!")

            # Show data
            st.subheader("📝 Sample Comments and Sentiment")
            st.dataframe(df[['comment', 'label']].head(10))

            # Show saved Bar Chart
            st.subheader("📊 Sentiment Bar Chart")
            bar_img = Image.open("output/sentiment_bar.png")
            st.image(bar_img, caption="Bar Chart of Sentiment Distribution", use_column_width=True)

            # Show saved Pie Chart
            st.subheader("🥧 Sentiment Pie Chart")
            pie_img = Image.open("output/sentiment_pie.png")
            st.image(pie_img, caption="Pie Chart of Sentiment Distribution", use_column_width=True)

            # Download results
            csv = df.to_csv(index=False)
            st.download_button("📥 Download Results as CSV", csv, file_name="sentiment_results.csv", mime="text/csv")

        except Exception as e:
            st.error(f"❌ Something went wrong: {e}")
