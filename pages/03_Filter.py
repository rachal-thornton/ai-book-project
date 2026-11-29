# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to hold the front-end logic using StreamLit.

# IMPORTS
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import streamlit as st

# Lets this page import the files in src/
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from src.app_data import load_model, show_books

# Title
st.title("Book Recommender Using Filtering")

# Load the trained model (only happens once)
books, tfidf_matrix, embeddings, options = load_model()

@st.cache_data
def genre_options(_books):
    """The 60 most common genres in the dataset."""
    counts = Counter(g for genres in _books["genre_list"] if isinstance(genres, list) for g in genres)
    return [genre for genre, _ in counts.most_common(60)]

# Main body
st.write("Not sure what to read? Narrow down the books by what you are looking for.")

genres = st.multiselect("Genres (books matching any of these)", genre_options(books))
min_rating = st.slider("Minimum rating", 0.0, 5.0, 3.5, 0.1)
min_liked = st.slider("Minimum % of readers who liked it", 0, 100, 80)
min_ratings = st.number_input("Minimum number of ratings", min_value=0, value=1000, step=500)
sort_by = st.selectbox("Sort by", ["Overall quality", "Highest rating", "Most rated"])
num_of_books = st.slider("Number of books to show", 5, 30, 10)

# Keep only books that meet every filter
keep = np.ones(len(books), dtype=bool)

if genres:
    keep &= books["genre_list"].apply(
        lambda g: isinstance(g, list) and any(genre in genres for genre in g)
    ).to_numpy()

keep &= (books["rating"].to_numpy(dtype=float) >= min_rating)
keep &= (books["likedpercent"].fillna(0).to_numpy(dtype=float) >= min_liked)
keep &= (books["numratings"].fillna(0).to_numpy(dtype=float) >= min_ratings)

filtered = books[keep]

# Sort and show the top books
sort_column = {"Overall quality": "quality", "Highest rating": "rating", "Most rated": "numratings"}[sort_by]
st.write(f"**{len(filtered):,}** books match your filters.")
show_books(filtered.sort_values(sort_column, ascending=False).head(num_of_books))