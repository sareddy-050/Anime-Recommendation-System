# Anime Recommendation System

This project develops a content-based anime recommendation system using the Anime dataset. The system recommends similar anime based on genre, type, episodes, rating, and community popularity.

## Topics Covered

* Data loading and exploration
* Missing value handling
* Data type conversion
* Genre preprocessing
* TF-IDF feature extraction
* One-Hot Encoding
* Numerical feature standardization
* Feature matrix construction
* Cosine similarity
* Content-based recommendation
* Recommendation function development
* Similarity threshold analysis
* Recommendation result evaluation
* Average similarity score analysis

## Feature Engineering

The recommendation system combines:

* Genre features using TF-IDF
* Anime type using One-Hot Encoding
* Episodes
* Rating
* Members

Numerical features are standardized using `StandardScaler` before calculating similarity.

## Recommendation Method

Cosine similarity is calculated between all anime feature vectors. The system then identifies the anime with the highest similarity scores and recommends them to the user.

The recommendation function supports:

* Anime name as input
* Number of recommendations
* Minimum similarity threshold

Different thresholds, including 0.3, 0.5, 0.7, and 0.8, are tested to understand how recommendation quantity changes with similarity requirements.

## Example Recommendations

The system generates recommendations for:

* Naruto
* One Piece
* Death Note

It also handles anime names that are not available in the dataset.

## Tools and Libraries

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

## File

`Recommendation System.ipynb`

This project demonstrates an end-to-end content-based recommendation workflow, including data preprocessing, feature engineering, TF-IDF, similarity calculation, recommendation generation, threshold analysis, and evaluation.

## Limitations

The system does not use individual user preferences or user-anime rating interactions. It relies only on the features available in the dataset.

## Future Improvements

* Collaborative filtering
* User-based recommendations
* Item-based recommendations
* Anime description analysis using NLP
* Hybrid recommendation systems
* Recommendation metrics such as Precision and Recall
