# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to look up book cover images from the Google Books API using book title and authors.

# IMPORTS
from concurrent.futures import ThreadPoolExecutor
import requests

# CONSTANTS
GOOGLE_BOOKS_URL = "https://googleapis.com"
HEADERS = {"User-Agent": "MetaReads/1.0 (rachal.thornton@go.winona.edu)"}

def get_book_cover(title=None, author=None):
    '''Fetch a book's cover from Google's API using title and author,
    cannot use ISBN since CSV data file is saved with scientific notation.'''

    # Get book's title and author
    if title:
        query = f"intitle:{title}"
        if author:
            query += f"inauthor:{author}"
    else:
        return None

    # Try to get book cover url
    try: 
        # Get request response
        response = requests.get(
            GOOGLE_BOOKS_URL, 
            params={"q": query, "maxResults": 1, "printType": "books"},
            timeout=10
            )

        # Check for bad response code (anything that isn't 200)
        if response.status_code != 200:
            return None

        # Get json data and items
        data = response.json()
        items = data.get("items", [])
        if not items:
            return None

        # Set image link
        image_links = items[0].get("volumeInfo", {}).get("imageLinks", {})
        # Prefer thumbnail over smallThumbnail
        cover_url = image_links.get("thumbnail") or image_links.get("smallThumbnail")

        # Check if cover_url exists
        if cover_url:
            # Ensure HTTPS and remove the curled page-edge effect
            cover_url = cover_url.replace("http://", "https://").replace("&edge=curl", "")
        return cover_url
    
    # Handle errors
    except requests.RequestException:
        return None

# TESTING
if __name__ == "__main__":
    url1 = get_book_cover("A Bride Most Begrudging", "Deeanne Gist")
    print("Test 1 valid:", url1)
    
    url2 = get_book_cover("Emma Who Saved My Life", "Wilton Barnhardt")
    print("Test 2 valid:", url2)