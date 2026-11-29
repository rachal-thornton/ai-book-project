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

# CONSTANTS
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOOKS_PATH = PROJECT_ROOT / "data" / "books.csv"
CLEANED_PATH = PROJECT_ROOT / "data" / "books_cleaned.csv"

# Functions
@st.cache_resource(show_spinner="Loading books...")

def load_model():
    '''Clean and train once, then cache to reuse for every page.'''
    books = clean_books(BOOKS_PATH, CLEANED_PATH)
    books, vectorizer, tfidf_matrix = train_recommender(books)

    # TODO: handle embeddings
    embeddings = None

    # Options for search box
    popularity = pd.to_numeric(books["numratings"], errors="coerce").fillna(0)
    order = popularity.sort_values(ascending=False).index
    labels = books["titles"] + " — " + books["author"]
    options = dict(zip(labels.loc[order], (int(i) for i in order)))

    return books, tfidf_matrix, embeddings, options