# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: Run once to create data/embeddings.npz for the StreamLit app.

# IMPORTS
from pathlib import Path
from data_processing import clean_books
from recommender import train_recommender
from embeddings import embed_books

# Input/output paths
project_root = Path.cwd()
input_path = project_root / "data" / "books.csv"
output_path = project_root / "data" / "books_cleaned.csv"
embeddings_path = project_root / "data" / "embeddings.npz"

# Clean and prepare books
books = clean_books(input_path, output_path)
books, vectorizer, tfidf_matrix = train_recommender(books)

# Create or reload the embeddings
embed_books(books, embeddings_path)