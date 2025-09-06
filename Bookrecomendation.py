import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# Sample dataset
books = pd.DataFrame({
    'book_id': [1, 2, 3, 4, 5],
    'title': ['Harry Potter', 'Lord of the Rings', 'The Hobbit', 'Game of Thrones', 'Sherlock Holmes'],
    'genre': ['Fantasy', 'Fantasy', 'Fantasy', 'Fantasy', 'Mystery']
})

ratings = pd.DataFrame({
    'user_id': [1, 1, 2, 2, 3, 3],
    'book_id': [1, 2, 2, 3, 4, 5],
    'rating': [5, 4, 5, 4, 3, 5]
})

# ---------------- Content-Based Filtering ----------------
def recommend_content_based(book_title, explain=False):
    vectorizer = CountVectorizer()
    genre_matrix = vectorizer.fit_transform(books['genre'])
    cosine_sim = cosine_similarity(genre_matrix)

    indices = pd.Series(books.index, index=books['title'])
    idx = indices[book_title]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:3]

    book_indices = [i[0] for i in sim_scores]
    recs = books['title'].iloc[book_indices].tolist()

    if explain:
        return recs, [f"Recommended because genre is similar: {books['title'].iloc[i]}" for i in book_indices]
    return recs

# ---------------- Collaborative Filtering ----------------
def recommend_collaborative(user_id, explain=False):
    user_book_matrix = ratings.pivot_table(index='user_id', columns='book_id', values='rating').fillna(0)
    similarity = cosine_similarity(user_book_matrix)

    user_index = user_id - 1
    sim_scores = list(enumerate(similarity[user_index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:]

    similar_user = sim_scores[0][0] + 1
    recs = ratings[ratings['user_id'] == similar_user]['book_id'].tolist()
    rec_books = books[books['book_id'].isin(recs)]['title'].tolist()

    if explain:
        return rec_books, [f"Recommended because user {similar_user} has similar tastes."]
    return rec_books

# ---------------- Hybrid Recommendation ----------------
def hybrid_recommendation(user_id, book_title, explain=False):
    content_recs, content_explain = recommend_content_based(book_title, explain=True)
    collab_recs, collab_explain = recommend_collaborative(user_id, explain=True)

    combined = list(set(content_recs + collab_recs))
    explanations = content_explain + collab_explain if explain else None

    if explain:
        return combined, explanations
    return combined

# ---------------- Example Outputs ----------------
if _name_ == "_main_":
    print("Content-Based Recommendation for Harry Potter:", recommend_content_based("Harry Potter", explain=True))
    print("Collaborative Recommendation for User 1:", recommend_collaborative(1, explain=True))
    print("Hybrid Recommendation for User 1 + Harry Potter:", hybrid_recommendation(1, "Harry Potter", explain=True))