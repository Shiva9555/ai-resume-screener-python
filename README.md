# AI Resume Screener — Python NLP

> A portfolio / learning project by **Kuruva Siva** demonstrating NLP-based resume screening with TF-IDF and cosine similarity.

## Overview
This project ranks sample resumes against a job description by converting text into TF-IDF vectors and measuring cosine similarity. It is a transparent, explainable baseline for understanding how applicant-tracking style matching works — not a production hiring system.

## Problem Statement
Recruiters receive many resumes for one role. A simple, explainable text-similarity method can help shortlist resumes whose skills and experience language best match a job description, while a human makes the final decision.

## Tech Stack & Keywords
Python · SQL · Machine Learning · Data Science · Generative AI · NLP · TF-IDF · Cosine Similarity · scikit-learn · Pandas

## Features
- Text cleaning: lowercasing, punctuation and stop-word handling
- TF-IDF vectorization of resumes + job description
- Cosine-similarity ranking with percentage match scores
- Keyword-overlap explanation for each ranked resume
- Sample data included in `main.py` so it runs immediately

## How to Run
```bash
pip install scikit-learn pandas
python main.py
```
Edit the `JOB_DESCRIPTION` and `RESUMES` variables in `main.py` to try your own text.

## Project Structure
```
ai-resume-screener-python/
├── README.md
└── main.py
```

## Future Improvements
- PDF/DOCX resume parsing
- Sentence embeddings (e.g. Sentence-BERT) for semantic matching
- Skill extraction and a Streamlit web UI
- Fairness checks so screening does not introduce bias

## Author
**Kuruva Siva** — Data Science & AI | NASSCOM Gold certified
- Portfolio: https://shiva9555.github.io/kuruva-siva/
- LinkedIn: https://www.linkedin.com/in/kuruva-siva/
- GitHub: https://github.com/Shiva9555

*Portfolio/learning project. Sample data only; no accuracy or hiring-performance claims are made.*
