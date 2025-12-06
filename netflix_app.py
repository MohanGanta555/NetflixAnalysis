

import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import os


# 1. PAGE CONFIGURATION

st.set_page_config(page_title="Netflix Analytics Dashboard", layout="wide")
st.markdown("<h1 style='text-align: center; color: #E50914;'>🎬 Netflix Insights & Recommender</h1>", unsafe_allow_html=True)


# 2. LOAD DATA

@st.cache_data
def load_data():
    file_path = "netflix_titles.csv"

    # Check if file exists
    if not os.path.exists(file_path):
        st.error(f"❌ Dataset not found! Please make sure '{file_path}' is in the same folder as app.py.")
        st.stop()

    df = pd.read_csv(file_path)

    # Convert date column
    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

    # Fill missing values
    df.fillna({
        'director': 'Unknown',
        'cast': 'Unknown',
        'country': 'Unknown',
        'rating': 'Unknown',
        'description': '',
        'listed_in': 'Unknown'
    }, inplace=True)

    # Drop duplicates
    df.drop_duplicates(inplace=True)
    return df

df = load_data()


# 3. SIDEBAR FILTERS

st.sidebar.title("Filters")

# Filter by Type
content_type = st.sidebar.multiselect(
    "Select Type",
    options=df['type'].unique(),
    default=df['type'].unique()
)

# Filter by Genre
selected_genre = st.sidebar.text_input("Search Genre")

# Filter by Year Range
min_year, max_year = st.sidebar.slider(
    "Release Year Range",
    int(df['release_year'].min()),
    int(df['release_year'].max()),
    (2000, 2021)
)

# Apply Filters

filtered_df = df[
    (df['type'].isin(content_type)) &
    (df['release_year'].between(min_year, max_year)) &
    (df['listed_in'].str.contains(selected_genre, case=False, na=False))
]

st.markdown(f"<h3>Total Titles Found: {filtered_df.shape[0]}</h3>", unsafe_allow_html=True)
st.dataframe(filtered_df[['title', 'type', 'release_year', 'listed_in', 'country', 'rating', 'duration']])


# 4. TABS FOR VISUALIZATIONS

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Content Over Years", 
    "🎥 Movies vs TV Shows", 
    "🎭 Top Genres", 
    "📊 Advanced Insights"
])

# TAB 1  CONTENT GROWTH OVER YEARS

with tab1:

    growth_df = filtered_df.groupby(['release_year', 'type']).size().reset_index(name='count')
    fig = px.line(
        growth_df,
        x="release_year",
        y="count",
        color="type",
        markers=True,
        color_discrete_map={"Movie": "#0EF4EC", "TV Show": "#C913CF"},
        title="Content Growth Over Years"
    )
    fig.update_layout(plot_bgcolor="#1E1E1E", paper_bgcolor="#1E1E1E", font=dict(color="white"))
    st.plotly_chart(fig, use_container_width=True)


# TAB 2  MOVIES VS TV SHOWS

with tab2:
    type_counts = filtered_df['type'].value_counts().reset_index()
    type_counts.columns = ["type", "count"]

    fig = px.bar(
        type_counts,
        x="type",
        y="count",
        color="type",
        color_discrete_map={"Movie": "#0EF4EC", "TV Show": "#C913CF"},
        title="Movies vs TV Shows"
    )
    fig.update_layout(plot_bgcolor="#1E1E1E", paper_bgcolor="#1E1E1E",font=dict(color="white"))
    st.plotly_chart(fig, use_container_width=True)


# TAB 3 → TOP GENRES

with tab3:
    top_genres = (
        filtered_df['listed_in']
        .str.split(',')
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
        .reset_index()
    )
    top_genres.columns = ["Genre", "Count"]

    fig = px.bar(
        top_genres,
        x="Count",
        y="Genre",
        orientation="h",
        color="Count",
        color_continuous_scale="viridis",
        title="Top 10 Genres"
    )
    fig.update_layout(plot_bgcolor="#222222", paper_bgcolor="#222222", font=dict(color="white"))
    st.plotly_chart(fig, use_container_width=True)


# TAB 4 → ADVANCED INSIGHTS

with tab4:
    st.subheader("📌 Advanced Netflix Insights")

    col1, col2 = st.columns(2)

    # Top Directors
    with col1:

        top_directors = (
            filtered_df[filtered_df['director'] != 'Unknown']['director']
            .value_counts()
            .head(10)
            .reset_index()
        )

        top_directors.columns = ["Director", "Count"]
        fig = px.bar(
            top_directors,
            x="Director",
            y="Count",
            color="Count",
            color_continuous_scale="reds",
            title="🎬 Top 10 Directors"
        )
        st.plotly_chart(fig, use_container_width=True)

    # Top Actors
    with col2:

        top_actors = (
            filtered_df[filtered_df['cast'] != 'Unknown']['cast']
            .str.split(',')
            .explode()
            .str.strip()
            .value_counts()
            .head(10)
            .reset_index()
        )

        top_actors.columns = ["Actor", "Count"]
        fig = px.bar(
            top_actors,
            x="Actor",
            y="Count",
            color="Count",
            color_continuous_scale="Blues",
            title="🎭 Top 10 Actors"
        )
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    # Top Countries
    with col3:
        top_countries = (
            filtered_df[filtered_df['country'] != 'Unknown']['country']
            .str.split(',')
            .explode()
            .str.strip()
            .value_counts()
            .head(10)
            .reset_index()
        )
        top_countries.columns = ["Country", "Count"]
        fig = px.bar(
            top_countries,
            x="Country",
            y="Count",
            color="Count",
            color_continuous_scale="greens",
            title="🌎 Top 10 Countries"
        )
        st.plotly_chart(fig, use_container_width=True)

    # Ratings Distribution
    with col4:
        ratings_df = filtered_df['rating'].value_counts().reset_index()
        ratings_df.columns = ["Rating", "Count"]
        fig = px.pie(
            ratings_df,
            values="Count",
            names="Rating",
            title="📌 Ratings Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

# 5. MOVIE & TV SHOW RECOMMENDER

st.markdown("---")
st.subheader("🎥 Movie & TV Show Recommendation")
search_title = st.text_input("Enter a Movie or TV Show Title:")

if search_title:
    tfidf = TfidfVectorizer(stop_words="english")
    filtered_df['description'] = filtered_df['description'].fillna('')
    tfidf_matrix = tfidf.fit_transform(filtered_df['description'])
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

    indices = pd.Series(filtered_df.index, index=filtered_df['title']).drop_duplicates()

    if search_title in indices:
        idx = indices[search_title]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:6]
        recommended_indices = [i[0] for i in sim_scores]
        st.write("### Recommended for You 🎯")
        st.table(filtered_df[['title', 'listed_in', 'description']].iloc[recommended_indices])
    else:
        st.error("❌ Title not found! Try another one.")

