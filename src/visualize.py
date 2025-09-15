import seaborn as sns
import matplotlib.pyplot as plt

def plot_sentiment_distribution(df):
    # Bar Chart using Seaborn
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df, palette={'Positive': 'green', 'Negative': 'red', 'Neutral': 'gray'})
    plt.title("Sentiment Distribution (Bar Chart)")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("output/sentiment_bar.png")
    plt.close()

    # Pie Chart using Matplotlib
    pie_data = df['label'].value_counts()
    plt.figure(figsize=(5, 5))
    plt.pie(pie_data, labels=pie_data.index, autopct='%1.1f%%', startangle=90, 
            colors=['green', 'red', 'gray'])
    plt.title("Sentiment Distribution (Pie Chart)")
    plt.axis('equal')  # Equal aspect ratio ensures the pie is circular.
    plt.tight_layout()
    plt.savefig("output/sentiment_pie.png")
    plt.close()
