# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to train and recommend a user books based on their entered favorite books.

# IMPORTS
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize

# CONSTANTS
# Percentage of how important each attribute is to recommending a book-- must equal 1.0
DEFAULT_WEIGHTS = {
    "bayesian": 0.4,     # Bayesian rating-- will prevent books with high-score reviews but low number of reviewers from dominating ranking 
    "liked": 0.3,        # Liked percentage
    "five_stars": 0.2,   # 5 star rating percentage
    "awards": 0.1        # Book awards percentage
}

# FUNCTIONS
def five_star_rate(ratingsbystars):
    """Calculates the percentage of 5 star ratings for a book
    based on the 'ratingsByStars' column in the dataset that holds
    ratings in the order of: [5, 4, 3, 2, 1]."""

    try:
        # Convert list of stars into NumPy array
        np_stars = np.asarray(ratingsbystars, dtype=float)

        if len(np_stars) == 5 and np_stars.sum() > 0:
            # Return number of 5 star ratings divided by total number of ratings
            return np_stars[0] / np_stars.sum()
        else: 
            # Return null if something is wrong with the stars array or number of ratings
            return np.nan
    except (TypeError, ValueError):
        return np.nan

def book_quality(books, weights=None):
    """Determines the overall quality for each book in the dataset given the provided weights,
    or uses default weights if none are provided. Provides a score between 0-1 of how well each book is liked."""
    weights = weights or DEFAULT_WEIGHTS
    parts = {}  # Stores each quality measurement 

    # Bayesian rating
    if "rating" in books and "numratings" in books:
        rating = pd.to_numeric(books["rating"], errors="coerce").astype("float64") # Average rating for the book
        num_ratings = pd.to_numeric(books["numratings"], errors="coerce").astype("float64").fillna(0) # Total number of ratings the book recieved
        avg_rating = rating.mean() # Average book rating across whole dataset
        median_ratings = max(float(num_ratings.median()), 1.0) # Median number of ratings across whole dataset

        # Bayesian calculation-- will prevent books with high-score reviews but low number of reviewers from dominating ranking 
        parts["bayesian"] = (num_ratings / (num_ratings + median_ratings)) * rating.fillna(avg_rating) + (median_ratings / (num_ratings + median_ratings)) * avg_rating 

    # Liked percentage-- Returns percentage of readers who liked the book
    if "likedpercent" in books:
        parts["liked"] = pd.to_numeric(books["likedpercent"], errors="coerce").astype("float64")

    # 5 star percentage-- Returns proportion of 5 star ratings
    if "ratingsbystars" in books:
        parts["five_stars"] = books["ratingsbystars"].apply(five_star_rate)

    # Awards-- Returns how many awards each book received
    if "awards" in books:
        # Checks awards is in a list format, uses natural log of 1 + award count to apply diminishing returns to books with large number of awards
        parts["awards"] = np.log1p(books["awards"].apply(lambda a: len(a) if isinstance(a, list) else 0))

    # Get rid of measurements without a defined weight
    parts = {key: value for key, value in parts.items() if key in weights}

    # If no quality measurements available, return an array of zeros 
    if not parts:
        return np.zeros(len(books))

    # Calculate total weight of available measurements
    total = sum(weights[key] for key in parts)

    # Combine measurements into an overall quality score between 0 and 1
    score = sum(weights[key] * parts[key].rank(pct=True).fillna(0.5) for key in parts) / total

    # Return the quality scores for each book as a NumPy array that cooresponds to the same row as the book
    return score.to_numpy(dtype=float)

def train_recommender(books):
    """Train a model to vectorize book information."""

    # Copy books data to avoid altering original
    books = books.copy()

    # Score how well-liked each book is
    books["quality"] = book_quality(books)

    # Keep original genre list for filtering
    books["genre_list"] = books["genres"]

    # Convert genre lists into plain text
    books["genres"] = books["genres"].apply(
        lambda x: " ".join(x) if isinstance(x, list) else str(x)
    )

    # Keep track of main author and series name to limit repeats
    books["author_key"] = books["author"].fillna("").astype(str).str.split(",").str[0].str.strip().str.casefold()

    if "series" in books:
        # Get rid of book number in series
        books["series_key"] = (books["series"].fillna("").astype(str).str.replace(r"\s*[#(].*$", "", regex=True).str.strip().str.casefold())
    else:
        books["series_key"] = ""

    # Combine metadata about each book into one field
    # Remove the author metadata to prevent a strong same-author bias
    books["combined_meta"] = (
        books["title"].fillna("").astype(str) + " " +
        books["description"].fillna("").astype(str) + " " +
        books["genres"].fillna("").astype(str)
    )

    # Convert book text into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        stop_words="english",   # Remove common English words from being stored
        max_features=50000,     # Max number of words to store
        ngram_range=(1, 2),     # Store 1 or 2-word phrases
        min_df=2,                # Only store words that appear in 2 or more books
        sublinear_tf=True       # Repeated occurances of a word in a book have diminishing returns
    )

    # Fit model on book metadata
    tfidf_matrix = vectorizer.fit_transform(books["combined_meta"])

    return books, vectorizer, tfidf_matrix

def find_fav_indices(fav_titles, books):
    '''Find the row in the dataset of each favorite title from the user.'''
    # Normalize titles in dataset
    normalized_titles = books["title"].fillna("").str.casefold().to_numpy()

    # Choose book with higher number of ratings if book shares a title
    if "numratings" in books:
        popularity = pd.to_numeric(books["numratings"], errors="coerce").fillna(0).to_numpy()
    else:
        popularity = np.zeros(len(books))

    fav_indices = []
    found = []

    for position, title in enumerate(fav_titles):
        if isinstance(title, str) and title.strip():
            matches = np.flatnonzero(normalized_titles == title.strip().casefold())
        
        if len(matches):
            fav_indices.append(int(matches[np.argmax(popularity[matches])]))
            found.append(position)

    return fav_indices, found

def profile_scores(matrix, fav_indices, fav_weights):
    """Similarity between every book and the (weighted) average of the favorite books."""

    if sparse.issparse(matrix):
        # Weighted average of favorite TF-IDF vectors
        user_profile = normalize(sparse.csr_matrix(fav_weights) @ matrix[fav_indices])
        return linear_kernel(user_profile, matrix).ravel()

    user_profile = normalize((fav_weights @ matrix[fav_indices]).reshape(1, -1))
    return matrix @ user_profile.ravel()

def limit_repeats(books, rows, max_per_author, max_per_series):
    '''Return position from ranked dataset rows of positions to keep,
    skip a book once its author or series has reached max allowed.'''

    authors = books["author_key"].to_numpy()
    series = books["series_key"].to_numpy()
    author_counts = {}
    series_counts = {}
    kept = []

    # Enumerate through the ranked rows
    for position, row in enumerate(rows):
        author = authors[row]
        book_series = series[row]   # An empty series means the book is not part of one

        # Skip once max cap is hit
        if max_per_author and author and author_counts.get(author, 0) >= max_per_author:
            continue
        if max_per_series and book_series and series_counts.get(book_series, 0) >= max_per_series:
            continue

        kept.append(position)
        author_counts[author] = author_counts.get(author, 0) + 1
        series_counts[book_series] = series_counts.get(book_series, 0) + 1

    return kept

def recommend_from_indices(
    fav_indices,            # Dataset rows of the user's favorite books
    books,                  # Books dataset
    tfidf_matrix,           # TF-IDF model
    embeddings=None,        # Embedding model (None = TF-IDF only)
    fav_weights=None,       # How much each favorite counts (e.g. star ratings), defaults to equal
    num_of_rec=10,          # Max number of recommendations defaults to 10
    tfidf_share=0.5,        # 0-1: how much the hybrid relies on TF-IDF vs embeddings
    quality_share=0.2,      # 0-1: how much well-liked books are favored over pure similarity
    pool_size=1000,         # Only the most similar books are re-ranked by quality
    max_per_author=1,       # Max books by the same author in resuls
    max_per_series=1,        # Max books from the same series in result
    diversity_share=0.35,    # Weight to avoid redundant recommendations
    exclude_fav_authors=True # Boolean to allow users to completely exclude authors from their recommended books
):
    """Recommend books from favorite books given as dataset rows.
    Use a content-based hybrid model, quality rankings, and MMR diversity."""

    # Weight each favorite (equal by default), scaled so the weights add up to 1
    if fav_weights is None:
        fav_weights = np.ones(len(fav_indices))

    fav_weights = np.asarray(fav_weights, dtype=float)
    fav_weights = fav_weights / fav_weights.sum()

    # Similarity between the user profile and every book using words (TF-IDF)
    tfidf_scores = profile_scores(tfidf_matrix, fav_indices, fav_weights)

    # Mix in similarity of meaning (embeddings) when available
    if embeddings is not None:
        emb_scores = profile_scores(embeddings, fav_indices, fav_weights)

        # The two models score on different scales, so standardize before mixing
        tfidf_std = (tfidf_scores - tfidf_scores.mean()) / (tfidf_scores.std() + 1e-9)

        emb_std = (emb_scores - emb_scores.mean()) / (emb_scores.std() + 1e-9)

        sim_score = (tfidf_share * tfidf_std + (1 - tfidf_share) * emb_std)
    else:
        sim_score = tfidf_scores

    # Create copy so original scores are untouched
    sim_score = sim_score.copy()

    # Exclude books the user has already selected as favorites
    sim_score[fav_indices] = -np.inf

    # Find authors the user already enjoys
    fav_authors = set(books.iloc[fav_indices]["author_key"].dropna().tolist())

    # Exclude user-favorite authors to encourage new book discovery
    if exclude_fav_authors:
        author_keys = books["author_key"].to_numpy()

        for i, author in enumerate(author_keys):
            if author in fav_authors:
                sim_score[i] = -np.inf

    # Keep only the most similar books with positive scores as candidates
    ranked_indices = np.argsort(sim_score)[::-1][:pool_size]
    candidates = ranked_indices[np.isfinite(sim_score[ranked_indices])]

    if len(candidates) == 0:
        return books.iloc[0:0].copy()

    # Scale candidate similarity to 0-1, then blend with how well liked each book is
    cand_scores = sim_score[candidates]
    similarity = (cand_scores - cand_scores.min()) / (cand_scores.max() - cand_scores.min() + 1e-9)
    quality = books["quality"].to_numpy()[candidates] if "quality" in books else np.zeros(len(candidates))
    final_scores = (1 - quality_share) * similarity + quality_share * quality

    # Calculate similarity between candidate books,
    # helps MMR aboid recommending identical books
    if embeddings is not None:
        candidate_vec = embeddings[candidates]
    else:
        candidate_vec = tfidf_matrix[candidates]

    if sparse.issparse(candidate_vec):
        candidate_sim = linear_kernel(candidate_vec, candidate_vec)
    else:
        candidate_sim = (candidate_vec @ candidate_vec.T)

    # Normalize similarity between pairs
    candidate_sim = np.clip(candidate_sim, 0, 1)

    # Store author and series information
    authors = books["author_key"].to_numpy()
    series = books["series_key"].to_numpy()

    selected = []
    remaining = set(range(len(candidates)))

    author_counts = {}
    series_counts = {}

    # Select recommendations one at a time using MMR
    while remaining and len(selected) < num_of_rec:
        best_position = None
        best_score = -np.inf

        for position in remaining:
            book_index = candidates[position]
            author = authors[book_index]
            book_series = series[book_index]

            # Limit repeated authors
            if (max_per_author and author and author_counts.get(author, 0) >= max_per_author):
                continue

            # Limit repeated series
            if (max_per_series and book_series and series_counts.get(book_series, 0) >= max_per_series):
                continue

            # Calculate redundancy with previously selected books
            if selected:
                redundancy = max(candidate_sim[position, previous] for previous in selected)
            else:
                redundancy = 0

            # MMR score (relevance - redundancy)
            mmr_score = ((1 - diversity_share) * final_scores[position] - diversity_share * redundancy)

            if mmr_score > best_score:
                best_score = mmr_score
                best_position = position

        # Stop when no valid recommendations remain
        if best_position == None:
            break

        # Add selected book
        selected.append(best_position)
        remaining.remove(best_position)

        # Update author and series counts
        book_index = candidates[best_position]
        author = authors[book_index]
        book_series = series[book_index]

        author_counts[author] = (author_counts.get(author, 0) + 1)
        series_counts[book_series] = (series_counts.get(book_series, 0) + 1)

    # Get oriinal dataset row indices for selected recommendations
    selected_ind = candidates[selected]

    # Select the recommended books using their indices
    recommendations = books.iloc[candidates[selected_ind]].copy()

    # Include scores for each recommended book
    recommendations["sim_score"] = sim_score[selected_ind]
    recommendations["final_score"] = final_scores[selected]

    return recommendations

def recommend_books(
    fav_titles,         # User-entered favorite books
    books,              # Books dataset
    tfidf_matrix,       # Model
    num_of_rec=10,      # Max number of recommendations defaults to 10
    embeddings=None,    # Optional embedding model for the hybrid
    fav_weights=None,   # Optional weight for each favorite (same order as fav_titles)
    tfidf_share=0.5,
    quality_share=0.2,
    max_per_author=2,
    max_per_series=1,
    diversity_share=0.35,
    exclude_fav_authors=True
):
    """Recommend books based on user-entered favorite books."""

    # Find the positions of favorite books in the dataset
    fav_indices, found = find_fav_indices(fav_titles, books)

    # Check if no favorite titles were found in dataset
    if not fav_indices:
        print("No matching favorite books found.")
        return books.iloc[0:0].copy()

    # Keep the weights of only the favorites that were found
    if fav_weights is not None:
        fav_weights = [fav_weights[i] for i in found]

    return recommend_from_indices(
        fav_indices, 
        books, 
        tfidf_matrix, 
        embeddings=embeddings, 
        fav_weights=fav_weights,
        num_of_rec=num_of_rec, 
        tfidf_share=tfidf_share, 
        quality_share=quality_share,
        max_per_author=max_per_author, 
        max_per_series=max_per_series,
        diversity_share=diversity_share
        exclude_fav_authors=exclude_fav_authors
    )