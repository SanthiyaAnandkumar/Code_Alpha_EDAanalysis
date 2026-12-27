import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")
os.makedirs("output", exist_ok=True)
print("=" * 60)
print("       REVIEWPULSE - SMART DATA ANALYSIS")
print("=" * 60)
print("\n1. DATASET OVERVIEW")
print("-" * 45)
df = pd.read_csv("amazon_reviews.csv")
print("Dataset Shape:", df.shape)
print("\nFirst Five Records:")
print(df.head())
print("\nDataset Information:")
df.info()
print("\nColumn Names:")
print(df.columns.tolist())
print("\n2. DATA QUALITY ANALYSIS")
print("-" * 45)
missing = df.isnull().sum()
duplicates = df.duplicated().sum()
print("\nMissing Values:")
print(missing)
print("\nTotal Missing Values:", missing.sum())
print("Duplicate Records:", duplicates)
missing.to_csv("output/missing_values.csv")
print("\n3. DATA CLEANING")
print("-" * 45)
df = df.drop_duplicates().copy()
df["reviewText"] = df["reviewText"].fillna("")
df["reviewerName"] = df["reviewerName"].fillna("Unknown")
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
df.to_csv("output/cleaned_data.csv", index=False)
print("Cleaned Dataset Shape:", df.shape)
print("Remaining Missing Values:", df.isnull().sum().sum())
print("\n4. STATISTICAL SUMMARY")
print("-" * 45)
numeric = df.select_dtypes(include=np.number)
summary = numeric.describe()
print(summary)
summary.to_csv("output/summary_statistics.csv")
print("\n5. PRODUCT RATING ANALYSIS")
print("-" * 45)
rating_col = "overall"
ratings = pd.to_numeric(df[rating_col], errors="coerce")
valid_ratings = ratings.dropna()
print("Average Product Rating:",
      round(valid_ratings.mean(), 2))
print("Most Common Rating:",
      valid_ratings.mode().iloc[0])
print("Highest Rating:", valid_ratings.max())
print("Lowest Rating:", valid_ratings.min())
plt.figure(figsize=(9, 5))
sns.countplot(
    x=valid_ratings,
    color="steelblue"
)
plt.title("Amazon Product Rating Distribution")
plt.xlabel("Product Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("output/rating_distribution.png")
plt.close()
print("\n6. REVIEW LENGTH ANALYSIS")
print("-" * 45)
review_col = "reviewText"
lengths = df[review_col].fillna("").astype(str).str.len()
df["review_length"] = lengths
print("Average Review Length:",
      round(lengths.mean(), 2), "characters")
print("Longest Review:", lengths.max(), "characters")
print("Shortest Review:", lengths.min(), "characters")
plt.figure(figsize=(9, 5))
sns.histplot(
    lengths,
    bins=30,
    kde=True
)
plt.title("Customer Review Length Distribution")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("output/review_length.png")
plt.close()
print("\n7. CORRELATION ANALYSIS")
print("-" * 45)
if len(numeric.columns) >= 2:
    correlation = numeric.corr()
    print(correlation)
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )
    plt.title("Numerical Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("output/correlation_heatmap.png")
    plt.close()
print("\n8. ANOMALY DETECTION")
print("-" * 45)
invalid_ratings = (
    (valid_ratings < 1) | (valid_ratings > 5)
).sum()
print("Invalid Ratings:", invalid_ratings)
positive_percentage = (
    (valid_ratings >= 4).mean() * 100
)
print("High Rating Percentage:",
      round(positive_percentage, 2), "%")
Q1 = lengths.quantile(0.25)
Q3 = lengths.quantile(0.75)
IQR = Q3 - Q1
lower_limit = max(0, Q1 - 1.5 * IQR)
upper_limit = Q3 + 1.5 * IQR
outliers = (
    (lengths < lower_limit) |
    (lengths > upper_limit)
).sum()
print("Unusual Review Lengths:", outliers)
print("\n9. GENERATING INSIGHTS REPORT")
print("-" * 45)
with open("output/insights_report.txt", "w",
          encoding="utf-8") as file:
    file.write("REVIEWPULSE - EDA INSIGHTS REPORT\n")
    file.write("=" * 45 + "\n")
    file.write(f"\nTotal Records: {len(df)}")
    file.write(f"\nTotal Columns: {len(df.columns)}")
    file.write(f"\nDuplicate Records: {duplicates}")
    file.write(f"\nOriginal Missing Values: {missing.sum()}")
    file.write(
        f"\nRemaining Missing Values: {df.isnull().sum().sum()}"
    )
    file.write(
        f"\nAverage Product Rating: {valid_ratings.mean():.2f}"
    )
    file.write(
        f"\nMost Common Rating: {valid_ratings.mode().iloc[0]}"
    )
    file.write(
        f"\nHigh Rating Percentage: {positive_percentage:.2f}%"
    )
    file.write(
        f"\nAverage Review Length: {lengths.mean():.2f} characters"
    )
    file.write(
        f"\nLongest Review: {lengths.max()} characters"
    )
    file.write(
        f"\nUnusual Review Lengths: {outliers}"
    )
    file.write(
        f"\nInvalid Ratings: {invalid_ratings}"
    )
    file.write("\n\nAnalysis completed successfully.")
print("\n" + "=" * 60)
print("     REVIEWPULSE ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 60)
print("\nGenerated Files:")
for filename in os.listdir("output"):
    print(" -", filename)
print("\nAll charts and reports are saved in the OUTPUT folder.")
print("Thank you for using ReviewPulse!")