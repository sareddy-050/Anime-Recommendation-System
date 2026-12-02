
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import hstack

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Anime Recommendation System",
    page_icon="🎌",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main {
    background-color: #101827;
}
h1 {
    color: #FF4B4B;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #B0BEC5;
    font-size: 18px;
}
.anime-card {
    background-color: #202C3C;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 12px;
    border: 1px solid #34445A;
}
</style>
""", unsafe_allow_html=True)

st.title("🎌 Anime Recommendation System")

st.markdown(
    '<p class="subtitle">Discover anime similar to your favourites using Machine Learning!</p>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_data():
    df = pd.read_csv("anime.csv")

    required_columns = [
        "anime_id", "name", "genre", "type",
        "episodes", "rating", "members"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    df = df.drop_duplicates(subset="name").copy()

    df["genre"] = df["genre"].fillna("Unknown")
    df["type"] = df["type"].fillna("Unknown")

    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    ).fillna(df["rating"].median())

    df["members"] = pd.to_numeric(
        df["members"], errors="coerce"
    ).fillna(0)

    df["episodes"] = pd.to_numeric(
        df["episodes"].replace("Unknown", np.nan),
        errors="coerce"
    ).fillna(df["episodes"].replace(
        "Unknown", np.nan
    ).apply(pd.to_numeric, errors="coerce").median())

    df["episodes"] = df["episodes"].fillna(1)

    return df.reset_index(drop=True)


# ---------------- FEATURE ENGINEERING ----------------

@st.cache_resource
def build_model(df):

    # TF-IDF for genres
    tfidf = TfidfVectorizer(
        token_pattern=r'[^,]+'
    )

    genre_features = tfidf.fit_transform(
        df["genre"]
    )

    # One-Hot Encoding for anime type
    encoder = OneHotEncoder(
        handle_unknown="ignore"
    )

    type_features = encoder.fit_transform(
        df[["type"]]
    )

    # Standardize numerical features
    scaler = StandardScaler()

    numerical_features = scaler.fit_transform(
        df[["episodes", "rating", "members"]]
    )

    # Combine all features
    feature_matrix = hstack([
        genre_features,
        type_features,
        numerical_features
    ]).tocsr()

    # Nearest Neighbors using cosine distance
    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    model.fit(feature_matrix)

    return model


# ---------------- RECOMMENDATION FUNCTION ----------------

def recommend_anime(anime_name, df, model, number=5):

    matches = df[
        df["name"].str.casefold() == anime_name.casefold()
    ]

    if matches.empty:
        return None

    anime_index = matches.index[0]

    distances, indices = model.kneighbors(
        feature_matrix_placeholder(anime_index, model, df),
        n_neighbors=min(number + 1, len(df))
    )

    results = []

    for index, distance in zip(indices[0], distances[0]):

        if index == anime_index:
            continue

        anime = df.iloc[index]

        results.append({
            "Anime Name": anime["name"],
            "Genre": anime["genre"],
            "Type": anime["type"],
            "Episodes": int(anime["episodes"]),
            "Rating": round(float(anime["rating"]), 2),
            "Members": int(anime["members"]),
            "Similarity": round((1 - distance) * 100, 2)
        })

        if len(results) >= number:
            break

    return results


# ---------------- LOAD MODEL ----------------

try:
    df = load_data()

    # Build model and feature matrix
    tfidf = TfidfVectorizer(token_pattern=r'[^,]+')
    genre_features = tfidf.fit_transform(df["genre"])

    encoder = OneHotEncoder(handle_unknown="ignore")
    type_features = encoder.fit_transform(df[["type"]])

    scaler = StandardScaler()
    numerical_features = scaler.fit_transform(
        df[["episodes", "rating", "members"]]
    )

    feature_matrix = hstack([
        genre_features,
        type_features,
        numerical_features
    ]).tocsr()

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    model.fit(feature_matrix)

except Exception as e:
    st.error(f"Unable to load the recommendation system: {e}")
    st.stop()


# ---------------- USER INTERFACE ----------------

col1, col2 = st.columns([3, 1])

with col1:
    anime_names = sorted(df["name"].unique())

    selected_anime = st.selectbox(
        "🔍 Select your favourite anime",
        anime_names,
        index=None,
        placeholder="Search for Naruto, Death Note, One Piece..."
    )

with col2:
    number = st.slider(
        "Number of recommendations",
        min_value=3,
        max_value=15,
        value=5
    )

# ---------------- RECOMMENDATION BUTTON ----------------

if st.button("✨ Get Recommendations", use_container_width=True):

    if selected_anime:

        anime_index = df[
            df["name"] == selected_anime
        ].index[0]

        distances, indices = model.kneighbors(
            feature_matrix[anime_index],
            n_neighbors=min(number + 1, len(df))
        )

        st.success(
            f"Recommendations based on: {selected_anime}"
        )

        recommendations = []

        for idx, distance in zip(indices[0], distances[0]):

            if idx == anime_index:
                continue

            anime = df.iloc[idx]

            recommendations.append({
                "Anime Name": anime["name"],
                "Genre": anime["genre"],
                "Type": anime["type"],
                "Episodes": int(anime["episodes"]),
                "Rating": round(float(anime["rating"]), 2),
                "Members": int(anime["members"]),
                "Similarity": round(
                    (1 - distance) * 100, 2
                )
            })

            if len(recommendations) == number:
                break

        for i, anime in enumerate(recommendations, 1):

            with st.container(border=True):

                st.subheader(
                    f"🎬 {i}. {anime['Anime Name']}"
                )

                c1, c2, c3 = st.columns(3)

                c1.metric("⭐ Rating", anime["Rating"])
                c2.metric("🎯 Similarity", f"{anime['Similarity']}%")
                c3.metric("📺 Episodes", anime["Episodes"])

                st.write(f"**Genre:** {anime['Genre']}")
                st.write(f"**Type:** {anime['Type']}")
                st.write(f"**Members:** {anime['Members']:,}")

    else:
        st.warning("Please select an anime first!")

# ---------------- DATASET INFORMATION ----------------

st.divider()

st.subheader("📊 Dataset Information")

c1, c2, c3 = st.columns(3)

c1.metric("Total Anime", f"{len(df):,}")
c2.metric("Total Genres", df["genre"].nunique())
c3.metric("Average Rating", round(df["rating"].mean(), 2))

with st.expander("Explore Anime Dataset"):
    st.dataframe(df.head(100), use_container_width=True)

st.markdown("---")
st.markdown(
    "<center>Built with Python, Scikit-learn and Streamlit 🎌</center>",
    unsafe_allow_html=True
)
