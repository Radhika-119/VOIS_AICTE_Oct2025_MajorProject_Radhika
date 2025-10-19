import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Load the dataset with error handling
try:
    df = pd.read_csv('Netflix Dataset.csv')
    print("✅ Dataset loaded successfully.")
except FileNotFoundError:
    print("❌ Error: 'Netflix Dataset.csv' not found. Please ensure the file is in the current directory.")
    exit()

# Check basic structure
print("\n📋 Columns in dataset:", df.columns.tolist())

# --- Data Preprocessing ---

# Convert date column (some datasets use 'date_added' or 'Release_Date')
date_column = 'Release_Date' if 'Release_Date' in df.columns else 'date_added'
df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
df['Release_Year'] = df[date_column].dt.year
df = df.dropna(subset=['Release_Year'])
df['Release_Year'] = df['Release_Year'].astype(int)

# Handle missing values
if 'country' in df.columns:
    df['country'] = df['country'].fillna('Unknown')
else:
    df['Country'] = df.get('Country', 'Unknown').fillna('Unknown')

if 'type' in df.columns:
    df['type'] = df['type'].fillna('Unknown')
else:
    df['Type'] = df.get('Type', 'Unknown').fillna('Unknown')

# --- Objective 1: Movies vs TV Shows Over the Years ---
category_col = 'type' if 'type' in df.columns else 'Category'
category_trend = df.groupby(['Release_Year', category_col]).size().unstack().fillna(0)

plt.figure(figsize=(12, 6))
category_trend.plot(kind='line', marker='o')
plt.title('Distribution of Movies vs. TV Shows Over the Years')
plt.xlabel('Release Year')
plt.ylabel('Count')
plt.legend(title='Category')
plt.grid(True)
plt.show()

# Insights
print("\n🎬 Content Type Summary:")
print("Total Movies:", df[df[category_col] == 'Movie'].shape[0])
print("Total TV Shows:", df[df[category_col] == 'TV Show'].shape[0])
print("\nYearly Breakdown:")
print(category_trend.tail(10))

# --- Objective 2: Genre Analysis ---
# Use 'listed_in' for genres if present
genre_col = 'listed_in' if 'listed_in' in df.columns else 'Type'
genres = df[genre_col].str.split(', ').explode()
genre_counts = Counter(genres)
top_genres = pd.DataFrame(genre_counts.most_common(10), columns=['Genre', 'Count'])

# Bar plot for top genres
plt.figure(figsize=(10, 6))
sns.barplot(data=top_genres, x='Count', y='Genre', palette='Blues_r')
plt.title('Top 10 Most Common Genres')
plt.xlabel('Count')
plt.ylabel('Genre')
plt.show()

# Heatmap of genre popularity over time
genre_year = df.assign(Genres=df[genre_col].str.split(', ')).explode('Genres')
genre_trend = genre_year.groupby(['Release_Year', 'Genres']).size().unstack().fillna(0)

top_genre_list = top_genres['Genre'].tolist()
genre_trend_top = genre_trend[top_genre_list]

plt.figure(figsize=(12, 8))
sns.heatmap(genre_trend_top.T, cmap='Blues', annot=False)
plt.title('Genre Popularity Over Time (Top 10)')
plt.xlabel('Release Year')
plt.ylabel('Genre')
plt.show()

print("\n🎭 Top 10 Genres:")
print(top_genres)

# --- Objective 3: Country-Wise Contributions ---
country_col = 'country' if 'country' in df.columns else 'Country'
countries = df[country_col].str.split(', ').explode()
country_counts = Counter(countries)
top_countries = pd.DataFrame(country_counts.most_common(10), columns=['Country', 'Count'])

# Bar plot for top countries
plt.figure(figsize=(10, 6))
sns.barplot(data=top_countries, x='Count', y='Country', palette='viridis')
plt.title('Top 10 Contributing Countries')
plt.xlabel('Count')
plt.ylabel('Country')
plt.show()

# Pie chart for top countries
plt.figure(figsize=(8, 8))
plt.pie(top_countries['Count'], labels=top_countries['Country'], autopct='%1.1f%%', startangle=140)
plt.title('Country Contributions (Top 10)')
plt.show()

print("\n🌍 Top 10 Countries by Content Count:")
print(top_countries)

# --- Strategic Insights ---
print("\n--- 📊 Expected Outcomes and Strategic Recommendations ---")
print("- Evolution: Netflix has shifted towards more TV Shows in recent years (especially post-2015).")
print("- Top Genres: Dramas, Comedies, and International Movies dominate; Comedies and Action genres show growth.")
print("- Country Insights: The US leads, followed by India and UK; South Korea and Japan are emerging markets.")
print("- Recommendations:")
print("  - Focus on serialized TV content to match user engagement trends.")
print("  - Invest in rising genres (Documentaries, Sci-Fi, Thrillers).")
print("  - Expand regional production in fast-growing markets (India, South Korea).")
print("  - Use data-driven greenlighting for genre diversification.")
