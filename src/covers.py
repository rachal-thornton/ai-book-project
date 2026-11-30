# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to look up book cover images from the Google Books API using book title and authors.

# IMPORTS
from concurrent.futures import ThreadPoolExecutor
import requests
import streamlit as st

# CONSTANTS
GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"
HEADERS = {"User-Agent": "MetaReads/1.0 (rachal.thornton@go.winona.edu)"}
API_KEY = st.secrets["GOOGLE_BOOKS_API_KEY"]

def get_book_cover(title=None, author=None):
    '''Fetch a book's cover from Google's API using title and author,
    cannot use ISBN since CSV data file is saved with scientific notation.'''

    # Get book's title and author
    if title:
        query = f"intitle:\"{title.strip()}\""
        if author:
            # Split books with multiple authors 
            primary_author = author.split("/")[0].split(",")[0].strip()
            query += f"+inauthor:\"{primary_author}\""
    else:
        return None

    # Try to get book cover url
    try: 
        # Get request response
        response = requests.get(
            GOOGLE_BOOKS_URL, 
            headers=HEADERS,
            params={"q": query, "maxResults": 5, "printType": "books", "key": API_KEY},
            timeout=10
            )

        # Check for rate limits
        if response.status_code in (429, 403):
            err_info = response.json().get("error", {})
            reason = err_info.get("errors", [{}])[0].get("reason", "Rate limit exceeded")
            print(f"[Google Books API Limit] Status {response.status_code}: {reason}")
            return None

        # Check for bad response code (anything that isn't 200)
        if response.status_code != 200:
            return None

        # Get json data and items
        data = response.json()
        items = data.get("items", [])
        if not items:
            return None

        # Check top result for first available cover image link
        for item in items:
            # Set image link
            image_links = item.get("volumeInfo", {}).get("imageLinks", {})
            # Prefer thumbnail over smallThumbnail
            cover_url = image_links.get("thumbnail") or image_links.get("smallThumbnail")

            # Check if cover_url exists
            if cover_url:
                # Ensure HTTPS and remove the curled page-edge effect
                cover_url = cover_url.replace("http://", "https://").replace("&edge=curl", "")
                return cover_url
        
        return None
    
    # Handle errors
    except requests.RequestException:
        return None


# Cache results for speed
@st.cache_data(show_spinner=False)
def get_book_covers(title, author):
    '''Return multiple book covers from the Google Books API
    using threads.'''
    with ThreadPoolExecutor(max_workers=2) as T:
        return list(T.map(get_book_cover, title, author))