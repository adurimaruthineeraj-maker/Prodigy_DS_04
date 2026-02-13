# ==============================
# TASK 04 - SENTIMENT ANALYSIS
# ==============================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# ------------------------------
# 1. Load Dataset
# ------------------------------

# Change filename as per your dataset
import os
# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "archive (1)", "social media data.csv.csv")
df = pd.read_csv(csv_path)

# Display first 5 rows
print(df.head())

# ------------------------------
# 2. Sentiment Analysis (from Addiction Score)
# ------------------------------

# Analyze Addicted_Score as sentiment indicator (low=positive, high=negative)
def get_sentiment_from_score(score):
    if score <= 3:
        return "Low Addiction (Positive)"
    elif score <= 6:
        return "Medium Addiction (Neutral)"
    else:
        return "High Addiction (Negative)"

df['Sentiment'] = df['Addicted_Score'].apply(get_sentiment_from_score)

print(df[['Addicted_Score', 'Mental_Health_Score', 'Sentiment']].head())

# ------------------------------
# 4. Sentiment Distribution
# ------------------------------

plt.figure(figsize=(10, 6))
sns.countplot(x='Sentiment', data=df)
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig('sentiment_distribution.png', dpi=100, bbox_inches='tight')
print("📊 Sentiment distribution plot saved as 'sentiment_distribution.png'")
plt.show()

# ------------------------------
# 5. Sentiment Percentage
# ------------------------------

sentiment_percent = df['Sentiment'].value_counts(normalize=True) * 100
print("\nSentiment Percentage:\n")
print(sentiment_percent)

# ------------------------------
# 6. WordCloud Visualization
# ------------------------------

# Create visualization from available data
all_words = " ".join(df['Most_Used_Platform'].astype(str).unique()) + " " + " ".join(df['Gender'].astype(str).unique())

wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_words)

plt.figure(figsize=(10, 6))
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Word Cloud of Social Media Data Features")
plt.tight_layout()
plt.savefig('wordcloud_visualization.png', dpi=100, bbox_inches='tight')
print("☁️  Word cloud visualization saved as 'wordcloud_visualization.png'")
plt.show()

# ------------------------------
# 7. Save Final Output
# ------------------------------

df.to_csv("sentiment_output.csv", index=False)

print("\n✅ Task 04 Completed Successfully!")
