"""
Movie Recommendation System

A content-based movie recommendation system using TF-IDF vectorization and cosine similarity.
"""

__version__ = "1.0.0"
__author__ = "Sutharson"
__email__ = "sutharsonmohan@gmail.com"

from .recommendation import MovieRecommender

__all__ = ["MovieRecommender"]
