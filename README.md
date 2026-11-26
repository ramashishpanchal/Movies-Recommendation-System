# 🎬 Movie Recommender System

A content-based movie recommendation system that suggests similar movies using **Natural Language Processing (NLP)** and **Cosine Similarity**. Give it a movie you like, and it returns the top matches based on plot, genres, cast, crew, and keywords.


## Overview

Recommender systems help users discover content they are likely to enjoy. This project implements a **content-based filtering** approach: movies are compared using their textual metadata, and the most similar ones are recommended.

## How It Works

1. **Data collection & cleaning** – Load movie metadata and handle missing values and duplicates.
2. **Feature selection** – Combine key fields (overview, genres, keywords, cast, director) into a single text column called `tags`.
3. **Text preprocessing (NLP)**
   - Lowercasing
   - Removing stop words and punctuation
   - Stemming / lemmatization
4. **Vectorization** – Convert text into numerical vectors using **TF-IDF** (`TfidfVectorizer`).
5. **Similarity computation** – Calculate **cosine similarity** between every pair of movie vectors:

   ```
   cosine_similarity(A, B) = (A · B) / (‖A‖ × ‖B‖)
   ```

   Values close to `1` mean the movies are very similar; values near `0` mean they share little in common.
6. **Recommendation** – For a chosen movie, sort the similarity scores and return the top *N* closest movies.

```
Raw Data → Preprocessing → Vectorization → Cosine Similarity → Top-N Recommendations
```

## Features

- Content-based recommendations from movie metadata
- NLP pipeline for cleaning and normalizing text
- Fast similarity lookup using a precomputed similarity matrix
- Created a dockerised image 

## Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.8+ |
| Data handling | Pandas, NumPy |
| NLP | NLTK / scikit-learn |
| Vectorization | `TfidfVectorizer` |
| Similarity | `sklearn.metrics.pairwise.cosine_similarity` |
| Notebook | Jupyter Notebook |
| API | FastAPI |


## Project Structure

```
movie-recommender-system/
│
├── api/
│   └── api.py
│
├── data/
│   ├── intermediate/
│   │    └── intermediate_data.csv
│   │ 
│   ├── processed/
│   │    ├── indices.pkl
│   │    ├── tfidf_matrix.pkl
│   │    └── tfidf.pkl
│   │
│   └── raw/
│        └── movies_metadata.csv
│
├── notebooks/
│   ├── Basic analysis and cleaning.ipynb
│   ├── NLP preprocessing.ipynb
│   └── recommendation.py
│
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/movie-recommender-system.git
   cd movie-recommender-system
   ```

2. **Create a virtual environment** *(recommended)*

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```


### Docker image

https://hub.docker.com/repository/docker/ramashishpanchal/recommend_movies/general

## Example Output

**Input:** `Avatar`

**Top 5 Recommendations:**

1. Avatar 2
2. The Inhabited Island
3. Thor: Ragnarok
4. Moontrap: Target Earth
5. A Trip to the Moon



