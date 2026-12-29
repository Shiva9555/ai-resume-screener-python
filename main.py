"""AI Resume Screener - portfolio project by Kuruva Siva.
Ranks sample resumes against a job description using TF-IDF + cosine similarity.
Run: pip install scikit-learn && python main.py
"""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

JOB_DESCRIPTION = """Data Scientist skilled in Python, SQL, Machine Learning,
NLP, scikit-learn, Pandas, data visualization and Generative AI."""

RESUMES = {
    "Candidate A": "Python developer with SQL, Pandas, scikit-learn, NLP and machine learning projects.",
    "Candidate B": "Java backend developer with Spring Boot, microservices and REST APIs.",
    "Candidate C": "Data analyst using SQL, Excel, Power BI and Python for dashboards and reporting.",
}

def clean(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower())

def rank_resumes(job, resumes):
    names = list(resumes)
    docs = [clean(job)] + [clean(resumes[n]) for n in names]
    matrix = TfidfVectorizer(stop_words="english").fit_transform(docs)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    job_words = set(clean(job).split())
    results = []
    for name, score in zip(names, scores):
        overlap = sorted(job_words & set(clean(resumes[name]).split()))
        results.append((name, round(float(score) * 100, 2), overlap))
    return sorted(results, key=lambda x: x[1], reverse=True)

if __name__ == "__main__":
    for rank, (name, score, keywords) in enumerate(rank_resumes(JOB_DESCRIPTION, RESUMES), 1):
        print(f"{rank}. {name}: {score}% match | keywords: {', '.join(keywords)}")
