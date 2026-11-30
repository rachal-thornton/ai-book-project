# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to hold shared setup code used by the StreamLit pages.

# IMPORTS
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from data_processing import clean_books
from recommender import train_recommender
from covers import get_book_covers

# CONSTANTS
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOOKS_PATH = PROJECT_ROOT / "data" / "books.csv"
CLEANED_PATH = PROJECT_ROOT / "data" / "books_cleaned.csv"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "embeddings.npz"

# Functions
@st.cache_resource(show_spinner="Loading books...")

def load_model():
    '''Clean and train once, then cache to reuse for every page.'''
    books = clean_books(BOOKS_PATH, CLEANED_PATH)
    books, vectorizer, tfidf_matrix = train_recommender(books)

    # Load embeddings if exists
    embeddings = None
    if EMBEDDINGS_PATH.exists():
        saved = np.load(EMBEDDINGS_PATH, allow_pickle=False)
        if len(saved["emb"]) == len(books):
            embeddings = saved["emb"]

    # Options for search box
    popularity = pd.to_numeric(books["numratings"], errors="coerce").fillna(0)
    order = popularity.sort_values(ascending=False).index
    labels = books["title"] + " — " + books["author"]
    options = dict(zip(labels.loc[order], (int(i) for i in order)))

    return books, tfidf_matrix, embeddings, options

def show_books(book_list):
    '''Display books with their cover, author, rating, and description.'''
    
    # Error handling or no books found
    if book_list.empty:
        st.warning("No books found.")
        return

    # Look up all covers at once
    covers = get_book_covers(book_list["title"].tolist(), book_list["author"].tolist())

    for (_, book), cover in zip(book_list.iterrows(), covers):
        cover_col, text_col = st.columns([1, 4])

        with cover_col:
            if cover:
                st.image(cover, width=120)
            else:
                st.caption("No cover available")

        with text_col:
            st.markdown(f"**{book['title']}**")
            st.write(f"by {book['author']}")

            # Rating details 
            details = []
            if pd.notna(book["rating"]):
                details.append(f"⭐ {book['rating']:.2f}")
            if pd.notna(book["likedpercent"]):
                details.append(f"{int(book['likedpercent'])}% liked")
            if pd.notna(book["numratings"]):
                details.append(f"{int(book['numratings']):,} ratings")
            if details:
                st.caption(" · ".join(details))

            # Shortened description
            description = str(book["description"])
            st.write(description[:300] + ("..." if len(description) > 300 else ""))

        st.divider()