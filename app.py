import streamlit as st
import pickle
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
from urllib.parse import quote

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    layout="wide"
)

# --------------------------------------------------
# LOAD ARTIFACTS
# --------------------------------------------------
movies_model = pickle.load(open("artifacts/movies_model.pkl", "rb"))
tfidf_matrix = pickle.load(open("artifacts/overview_matrix.pkl", "rb"))
indices = pickle.load(open("artifacts/indices.pkl", "rb"))

# --------------------------------------------------
# TMDB CONFIG
# --------------------------------------------------
TMDB_API_KEY = "6c4400c586d6fe752011106d4ff3000d"
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"

def get_poster(title):
    url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={quote(title)}"
    try:
        data = requests.get(url).json()
        if data.get("results"):
            poster_path = data["results"][0].get("poster_path")
            if poster_path:
                return POSTER_BASE_URL + poster_path
    except:
        pass
    return None

# --------------------------------------------------
# LANGUAGE MAP (ISO → FULL NAME)
# --------------------------------------------------
LANGUAGE_MAP = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "bn": "Bengali",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese"
}

movies_model["language_name"] = movies_model["original_language"].map(LANGUAGE_MAP)

# --------------------------------------------------
# GENRE OVERLAP FUNCTION
# --------------------------------------------------
def genre_overlap_score(genres_a, genres_b):
    if not isinstance(genres_a, list) or not isinstance(genres_b, list):
        return 0.0
    set_a, set_b = set(genres_a), set(genres_b)
    if not set_a:
        return 0.0
    return len(set_a & set_b) / len(set_a)

# --------------------------------------------------
# RECOMMEND FUNCTION (GENRE-AWARE)
# --------------------------------------------------
def recommend(title, language=None, top_n=8):
    title = title.lower()
    if title not in indices:
        return pd.DataFrame()

    idx = indices[title]

    # Base similarity
    sim_scores = cosine_similarity(
        tfidf_matrix[idx], tfidf_matrix
    ).flatten()

    ranked_indices = sim_scores.argsort()[::-1]
    ranked_indices = [i for i in ranked_indices if i < len(movies_model)]

    results = movies_model.iloc[ranked_indices].copy()

    # Remove selected movie itself
    results = results[results["title"].str.lower() != title]

    selected_genres = movies_model.iloc[idx]["genres_list"]

    # Compute final score
    results["final_score"] = results.apply(
        lambda row: 0.75 * sim_scores[row.name]
        + 0.25 * genre_overlap_score(selected_genres, row["genres_list"]),
        axis=1
    )

    results = results.sort_values("final_score", ascending=False)

    # Language filter
    if language and language != "All":
        results = results[results["language_name"] == language]

    return results.head(top_n)


# --------------------------------------------------
# UI — HEADER
# --------------------------------------------------
st.markdown(
    """
    <h1 style='color:white;'>Movie Recommendation System</h1>
    <p style='color:gray;'>
    Content-based recommendations using NLP (TF-IDF), cosine similarity,
    and genre-aware re-ranking
    </p>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# MOVIE DROPDOWN
# --------------------------------------------------
# Prepare year for display (UI-only)
movies_model["release_year"] = (
    pd.to_numeric(movies_model["release_year"], errors="coerce")
    .astype("Int64")
)

# Create display title with year
movies_model["display_title"] = movies_model.apply(
    lambda x: f"{x['title']} ({x['release_year']})"
    if pd.notna(x["release_year"])
    else x["title"],
    axis=1
)

movie_display = st.selectbox(
    "Select a movie",
    movies_model["display_title"].tolist()
)

selected_title = movie_display.rsplit(" (", 1)[0]


# --------------------------------------------------
# LANGUAGE DROPDOWN
# --------------------------------------------------
languages = sorted(
    movies_model["language_name"].dropna().unique()
)

language_choice = st.selectbox(
    "Filter by language",
    ["All"] + languages
)

if movie_display == "Choose a movie":
    st.info("Please select a movie to get recommendations.")
    st.stop()

# --------------------------------------------------
# SHOW SELECTED MOVIE POSTER
# --------------------------------------------------
selected_poster = get_poster(selected_title)
results = recommend(selected_title, language_choice)

if selected_poster:
    st.image(selected_poster, width=200)

# --------------------------------------------------
# RECOMMENDATIONS
# --------------------------------------------------
if st.button("Recommend"):
    results = recommend(selected_title, language_choice)

    if results.empty:
        st.warning("No recommendations found.")
        st.stop()

    st.subheader("Recommended Movies")

    cols = st.columns(4)
    for i, (_, row) in enumerate(results.iterrows()):
        with cols[i % 4]:
            poster = get_poster(row["title"])
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.markdown(
                    f"""
                    <div style="
                        height:360px;
                        background-color:#1f1f1f;
                        border-radius:8px;
                        padding:12px;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        text-align:center;
                        color:white;">
                        {row['title']}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown(
                f"<p style='color:white; font-size:14px;'>"
                f"{row['title']}<br>"
                f"<span style='color:gray;'>{row['language_name']}</span>"
                f"</p>",
                unsafe_allow_html=True
            )
