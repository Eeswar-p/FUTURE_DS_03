# -*- coding: utf-8 -*-
"""
Original file is located at
    https://colab.research.google.com/drive/1_rUYD2CaTK4IpM_f5CUwXpl7dqNVzNib
"""

!pip install textblob vaderSentiment wordcloud

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8,5)


from google.colab import files
uploaded = files.upload()

df = pd.read_csv(list(uploaded.keys())[0])
print("✅ Data Loaded Successfully!")
print(df.head())

print("\n🧹 Cleaning Data...")
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

df = df.dropna(subset=["course_recommendation_based_on_relevance"], how="any")
df["course_recommendation_based_on_relevance"] = pd.to_numeric(df["course_recommendation_based_on_relevance"], errors="coerce")

for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].astype(str).str.strip().str.lower()


print("✅ Cleaned Data Columns:", df.columns)

print("\n📊 Rating Distribution:")
rating_counts = df["course_recommendation_based_on_relevance"].value_counts().sort_index()

sns.barplot(x=rating_counts.index, y=rating_counts.values, palette="Blues_d")
plt.title("Distribution of Ratings (Based on Course Recommendation)")
plt.xlabel("Rating (1–10)")
plt.ylabel("Number of Responses")
plt.show()

avg_rating = df["course_recommendation_based_on_relevance"].mean().round(2)
print(f"⭐ Average Rating: {avg_rating}")
print("\n💬 Performing Sentiment Analysis...")

analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    if not isinstance(text, str):
        return "Neutral"
    score = analyzer.polarity_scores(text)["compound"]
    if score > 0.05:
        return "Positive"
    elif score < -0.05:
        return "Negative"
    else:
        return "Neutral"


feedback_column = "your_feedback_column_name"
if feedback_column in df.columns:
    df["sentiment"] = df[feedback_column].apply(get_sentiment)

    sentiment_counts = df["sentiment"].value_counts()
    print("\nSentiment Distribution:")
    print(sentiment_counts)

    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette="viridis")
    plt.title("Distribution of Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Responses")
    plt.show()
else:
    print(f"\n'{feedback_column}' not found in the dataframe. Skipping sentiment analysis.")

print("\n☁️ Generating Word Cloud...")

if feedback_column in df.columns:
    all_feedback = " ".join(df[feedback_column].dropna().tolist())

    if all_feedback:
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(all_feedback)

        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.title("Word Cloud of Feedback")
        plt.show()
    else:
        print("No feedback text available to generate word cloud.")
else:
    print(f"'{feedback_column}' not found in the dataframe. Skipping word cloud generation.")


print("\n📈 Insights & Recommendations")


if "sentiment" in df.columns:
    positive_feedback_count = df[df["sentiment"] == "Positive"].shape[0]
    negative_feedback_count = df[df["sentiment"] == "Negative"].shape[0]
    neutral_feedback_count = df[df["sentiment"] == "Neutral"].shape[0]

    print("\nSentiment-Based Insights:")
    print(f"- Number of Positive Feedback: {positive_feedback_count}")
    print(f"- Number of Negative Feedback: {negative_feedback_count}")
    print(f"- Number of Neutral Feedback: {neutral_feedback_count}")


print(f"\nAverage Rating (Based on Course Recommendation): {avg_rating}")
print("\n✅ Recommendations (Based on Average Course Recommendation Rating):")
if avg_rating < 5:
    print("- The course recommendation is low. Consider reviewing the course content, teaching methods, and relevance to student needs.")
elif avg_rating < 8:
    print("- Students have mixed feelings about recommending the course. Identify areas for improvement in course structure and student support.")
else:
    print("- Students highly recommend the course! Maintain the current standards and explore ways to further enhance the student experience.")


print("\n🎯 Project Completed Successfully!")