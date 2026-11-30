# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to hold the front-end logic using StreamLit.

# IMPORTS
import sys
from pathlib import Path
import streamlit as st

# Import files in src/
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from src.app_data import load_model, show_books
from src.recommender import recommend_from_indices

# Title
st.title("Book Recommender Using Algorithm")

# Main body
st.write("Don't see your favorite book listed? Try our filtered search instead!")
st.caption("Due to a limited number of books in the dataset, your favorite one might not be included. Sorry!")

# Load trained model
books, tfidf_matrix, embeddings, options = load_model()

# Search for books in database
picked = st.multiselect(
    "Search for your favorite books",
    options=list(options),
    max_selections=10,
    placeholder="Start typing..."
)

# User chooses how much they liked each book
fav_weights = []
if picked:
    st.write("Rank how much you liked each book")
for label in picked:
    fav_weights.append(st.slider(label, 1, 5, 5, key=f"weight_{label}"))

# Settings
with st.expander("Advanced settings"):
    if embeddings is not None:
        meaning_share = st.slider("Match on exact words (left) or on meaning (right)", 0.0, 1.0, 0.5, 0.1)
    else:
        meaning_share = 0.0
        st.caption("Matching on words only. Run `python src/build_embeddings.py` to also match on meaning.")

    quality_share = st.slider("How much to prefer user-liked books", 0.0, 0.5, 0.2, 0.05)
    diversity_share = st.slider("Recommendation diversity", 0.0, 0.8, 0.35, 0.05)
    max_per_author = st.slider("Max books per author", 1, 5, 1)
    exclude_fav_authors = st.checkbox("Only recommend new authors", value=True)
    max_per_series = st.slider("Max books per series", 1, 5, 1)
    num_of_rec = st.slider("Number of recommendations", 5, 20, 10)

# Recommend books
if st.button("Recommend books", disabled=not picked):
    with st.spinner("Finding your next reads..."):
        recommendations = recommend_from_indices(
            [options[label] for label in picked],
            books,
            tfidf_matrix,
            embeddings=embeddings,
            fav_weights=fav_weights,
            num_of_rec=num_of_rec,
            tfidf_share=1 - meaning_share,
            quality_share=quality_share,
            max_per_author=max_per_author,
            max_per_series=max_per_series,
            diversity_share=diversity_share,
            exclude_fav_authors=exclude_fav_authors
        )

        st.subheader("Your recommendations")
        show_books(recommendations)