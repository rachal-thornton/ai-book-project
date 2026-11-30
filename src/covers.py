# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to look up book cover images from the Open Library Covers API using ISBNs.

# IMPORTS
from concurrent.futures import ThreadPoolExecutor
import requests

# CONSTANTS
COVER_URL = "https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg?default=false"
HEADERS = {"User-Agent": "MetaReads/1.0 (rachal.thornton@go.winona.edu)"}

# Remember lookups already made 
cache = {}

# FUNCTIONS
def clean_isbn(isbn):
    """The dataset stores ISBNs as decimal numbers, so turn them into
    10 or 13 digit Strings. Returns None if the ISBN is missing or looks like a placeholder."""

    try:
        isbn = str(int(isbn))
    except (TypeError, ValueError, OverflowError):
        return None

    # Leading zeros are lost when stored as a number
    if len(isbn) == 9:
        isbn = isbn.zfill(10)

    # Return none if result doesn't look like actual ISBN
    if len(isbn) == 13 and not isbn.startswith(("978", "979")):
        return None

    return isbn if len(isbn) in (10, 13) else None

def get_cover_url(isbn):
    """Return the cover image URL for a cleaned ISBN, or None if Open Library has no cover."""

    if not isbn:
        return None
    if isbn in cache:
        return cache[isbn]

    url = COVER_URL.format(isbn=isbn)

    try:
        with requests.get(url, stream=True, timeout=10, headers=HEADERS) as response:
            result = url if response.status_code == 200 else None
    except requests.RequestException:
        return None

    cache[isbn] = result
    return result

def get_covers(isbns):
    """Look up many covers at once (in parallel). Returns a list of URLs or None, in the same order."""

    cleaned = [clean_isbn(isbn) for isbn in isbns]

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(get_cover_url, cleaned))

# TESTING
if __name__ == "__main__":
    isbn=9780680000000.0
    print(clean_isbn(isbn))
    