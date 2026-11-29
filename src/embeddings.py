# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to turn book text into vectors using a pre-trained sentence embedding model.

# IMPORTS
import hashlib
from pathlib import Path
import numpy as np

# CONSTANTS
MODEL_NAME = "all-MiniLM-L6-v2"

# FUNCTIONS
def book_text(books):
    """One string per book from its title, description, and genres.
    (No author since TF-IDF already uses it.)"""

    # Helper function to return String
    def to_text(x):
        if isinstance(x, list):
            return " ".join(str(i) for i in x)
        return x if isinstance(x, str) else ""

    # Return one String per book
    return (
        books["title"].apply(to_text) + ". " +
        books["description"].apply(to_text) + " Genres: " +
        books["genres"].apply(to_text)
    ).tolist()

def embed_books(books, cache_path):
    """Create an array of embeddings, one row per book.
    The first run is slow, so the result is saved to cache_path and reused afterward."""

    texts = book_text(books)
    key = hashlib.md5((MODEL_NAME + "\n".join(texts)).encode("utf-8")).hexdigest()

    # Reuse saved embeddings if the books have not changed
    cache_path = Path(cache_path)
    if cache_path.exists():
        saved = np.load(cache_path, allow_pickle=False)
        if str(saved["key"]) == key:
            print(f"Loaded saved embeddings from {cache_path}")
            return saved["emb"]

    # Imported here so the app does not need this library just to run
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    ).astype("float32")

    np.savez_compressed(cache_path, emb=embeddings, key=np.array(key))
    print(f"Saved embeddings {embeddings.shape} to {cache_path}")
    return embeddings