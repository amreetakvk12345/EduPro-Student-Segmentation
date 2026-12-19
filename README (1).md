# EduPro: Student Segmentation & Personalized Course Recommendation

A Streamlit analytics prototype that builds learner-level behavioural profiles, segments learners with K-Means, validates candidate cluster counts with silhouette scores, and ranks unseen courses using a transparent cluster-aware heuristic.

## Features
- Learner profile explorer
- K-Means segmentation and segment comparison
- Elbow/silhouette-ready clustering workflow (silhouette validation included)
- Personalized course ranking with category, level, rating and segment-popularity signals
- Category and level filters
- Downloadable learner and segment CSVs
- Data coverage warning for unmatched learner IDs

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Repository structure
- `app.py` — Streamlit interface
- `analysis.py` — feature engineering, clustering and recommendation functions
- `data/` — privacy-minimized CSV extracts used by the app
- `reports/` — generated learner profiles, segment summaries, validation results and project report

## Dataset and limitations
The source contains 99 user records, 60 course records, 60 teacher records and 99 transaction records. The model uses the 99 transaction records and 60 courses. These transactions represent 25 distinct learner IDs, of which only 12 match the Users sheet. Therefore, demographics are available for only 12 of the 25 transaction-linked learners. Names and email addresses have been removed from the analytical extracts.

The dataset is small and sparse for unsupervised learning. Segments and recommendations are exploratory decision-support outputs, not validated production personalization. The recommendation score is a weighted heuristic and Precision@K / engagement lift cannot be credibly established without labelled relevance outcomes, impression data or post-recommendation engagement logs.

## Reproducibility
The analysis uses fixed random state 42. Run:
```bash
python analysis.py
```

## Privacy
The `data/users.csv` file contains only UserID, Age and Gender. UserName and Email are excluded. Teacher records are not required for this learner-focused analysis and are not included in the app.
