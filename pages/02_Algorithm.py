# Author: Rachal Thornton
# Class: CS445-01 Artificial Intelligence
# Due: 11/30/26
# Desc: A program to hold the front-end logic using StreamLit

# IMPORTS
import streamlit as st

# Title
st.title("Book Recommender Using Algorithm")

# Main body
st.write("Don't see your favorite book listed? Try our filtered search to look for a new book instead!")
st.caption("Due to a limited number of books in the dataset, your favorite one might not be included. Sorry!")

# TODO: load model

# Search for books in database
picked = st.multiselect(
    "Search for your favorite books",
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
    quality_share = st.slider("How much to prefer user-liked books", 0.0, 0.5, 0.2, 0.05)
    num_of_recs = st.slider("Number of recommendations", 5, 20, 10)

# TODO: implement recommend books
'''if st.button("Recommend books", disabled=not picked):
    with st.spinner("Finding your next reads..."):
        #recommendations
        st.subheader("Your recommendations")'''