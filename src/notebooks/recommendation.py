from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import pickle

df=pd.read_csv("../data/intermediate/intermediate_data.csv")

with open("../data/processed/indices.pkl","rb") as f:
    indices = pickle.load(f)

with open("../data/processed/tfidf_matrix.pkl","rb") as f:
    tfidf_matrix = pickle.load(f)

def recommend(title,n=10):
    title=title.strip().title()
    if title not in indices:
        return ["movies not found"]

    idx=indices[title]
    sim_score=cosine_similarity(tfidf_matrix[idx],tfidf_matrix).flatten()
    similar_idx=sim_score.argsort()[::-1][1:n+1]
    return df['title'].iloc[similar_idx]
