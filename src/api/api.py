from fastapi import FastAPI,HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sklearn.metrics.pairwise import cosine_similarity
import os
import pandas as pd
import pickle

app=FastAPI(title="Movie recommender system",version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # for local streamlit
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)



BASE_DIR = "/app/src/data"

# BASE_DIR = "../data"       #need to change base dir when creating a docker file

DF_PATH=os.path.join(BASE_DIR,"intermediate/intermediate_data.csv") # it add '/' symbol 
INDICES_PATH=os.path.join(BASE_DIR,"processed/indices.pkl")
TFIDF_PATH=os.path.join(BASE_DIR,"processed/tfidf.pkl")
TFIDF_MATRIX_PATH=os.path.join(BASE_DIR,"processed/tfidf_matrix.pkl")


df=pd.read_csv(DF_PATH)

with open(f"{BASE_DIR}/processed/indices.pkl","rb") as f:
    indices = pickle.load(f)

with open(f"{BASE_DIR}/processed/tfidf_matrix.pkl","rb") as f:
    tfidf_matrix = pickle.load(f)

with open(f"{BASE_DIR}/processed/tfidf.pkl","rb") as f:
    tfidf = pickle.load(f)


@app.get("/api/v1/content")
def recommend(title:str,n:int=10):
    title=title.strip().title()
    if title not in indices:
        raise HTTPException(status_code=404, detail="Movie not found")

    idx=indices[title]
    sim_score=cosine_similarity(tfidf_matrix[idx],tfidf_matrix).flatten()
    similar_idx=sim_score.argsort()[::-1][1:n+1]
    return JSONResponse(status_code=200,
                        content={
                            "message":"Request successful",
                            "data":dict(df['title'].iloc[similar_idx])
                        })
