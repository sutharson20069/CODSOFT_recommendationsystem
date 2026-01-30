"""
Movie Recommendation System

A content-based movie recommendation system using TF-IDF vectorization and cosine similarity.
"""

import os
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .data_loader import DataLoader


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MovieRecommender:
    """
    A content-based movie recommendation system using TF-IDF vectorization.

    This class provides functionality to recommend movies based on their content
    descriptions using text similarity techniques.
    """

    def __init__(self, data_source: Optional[str] = None):
        """
        Initialize the MovieRecommender.

        Args:
            data_source (Optional[str]): Path to JSON file containing movie data.
                                       If None, uses default movie dataset.
        """
        self.df: pd.DataFrame = pd.DataFrame()
        self.tfidf_vectorizer: TfidfVectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix: np.ndarray = np.array([])
        self.cosine_sim_matrix: np.ndarray = np.array([])

        self._load_data(data_source)
        self._build_model()

    def _load_data(self, data_source: Optional[str] = None) -> None:
        """
        Load movie data from specified source.

        Args:
            data_source (Optional[str]): Path to JSON file or None for default data.
        """
        try:
            if data_source and os.path.exists(data_source):
                logger.info(f"Loading data from {data_source}")
                self.df = DataLoader.load_from_json(data_source)
            else:
                logger.info("Loading default movie data")
                self.df = DataLoader.load_default_data()

            # Validate and preprocess data
            if not DataLoader.validate_data(self.df):
                raise ValueError("Invalid movie data structure")

            self.df = DataLoader.preprocess_data(self.df)
            logger.info(f"Loaded {len(self.df)} movies")

        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def _build_model(self) -> None:
        """
        Build the TF-IDF vectorization and similarity matrix.
        """
        try:
            logger.info("Building TF-IDF model...")
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(
                self.df["description"]
            )

            logger.info("Computing cosine similarity matrix...")
            self.cosine_sim_matrix = cosine_similarity(
                self.tfidf_matrix, self.tfidf_matrix
            )

            logger.info("Model built successfully")

        except Exception as e:
            logger.error(f"Error building model: {e}")
            raise

    def recommend(self, title: str, top_n: int = 3) -> List[str]:
        """
        Get movie recommendations based on a given title.

        Args:
            title (str): The movie title to get recommendations for.
            top_n (int): Number of recommendations to return (default: 3).

        Returns:
            List[str]: List of recommended movie titles.

        Raises:
            ValueError: If the movie title is not found in the dataset.
        """
        if not isinstance(title, str):
            raise TypeError("Title must be a string")

        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer")

        # Find the index of the movie that matches the title
        movie_matches = self.df[self.df["title"].str.lower() == title.lower()]

        if movie_matches.empty:
            raise ValueError(
                f"Movie '{title}' not found in the dataset. Available movies: {list(self.df['title'])}"
            )

        idx = movie_matches.index[0]

        # Get the pairwise similarity scores of all movies with that movie
        sim_scores = list(enumerate(self.cosine_sim_matrix[idx]))

        # Sort the movies based on the similarity scores
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # Get the scores of the most similar movies (exclude the movie itself)
        sim_scores = sim_scores[1 : top_n + 1]

        # Get the movie indices
        movie_indices = [i[0] for i in sim_scores]

        # Get the similarity scores for debugging
        similarity_scores = [i[1] for i in sim_scores]

        # Return the top N most similar movies
        recommendations = self.df["title"].iloc[movie_indices].tolist()

        logger.info(f"Recommendations for '{title}': {recommendations}")
        logger.debug(f"Similarity scores: {similarity_scores}")

        return recommendations

    def get_all_movies(self) -> List[str]:
        """
        Get a list of all available movies in the dataset.

        Returns:
            List[str]: List of all movie titles.
        """
        return self.df["title"].tolist()

    def get_movie_info(self, title: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a specific movie.

        Args:
            title (str): The movie title.

        Returns:
            Optional[Dict[str, Any]]: Movie information or None if not found.
        """
        movie_matches = self.df[self.df["title"].str.lower() == title.lower()]

        if movie_matches.empty:
            return None

        movie = movie_matches.iloc[0]
        return {"title": movie["title"], "description": movie["description"]}

    def add_movie(self, title: str, description: str) -> None:
        """
        Add a new movie to the dataset.

        Args:
            title (str): Movie title.
            description (str): Movie description.

        Raises:
            ValueError: If movie already exists or inputs are invalid.
        """
        if not title or not description:
            raise ValueError("Title and description cannot be empty")

        # Check if movie already exists
        existing_movies = self.df[self.df["title"].str.lower() == title.lower()]
        if not existing_movies.empty:
            raise ValueError(f"Movie '{title}' already exists in the dataset")

        # Add new movie
        new_movie = pd.DataFrame([{"title": title, "description": description}])
        self.df = pd.concat([self.df, new_movie], ignore_index=True)

        # Rebuild the model with updated data
        self._build_model()

        logger.info(f"Added new movie: '{title}'")


if __name__ == "__main__":
    # Example usage
    try:
        recommender = MovieRecommender()

        print("Available movies:")
        for movie in recommender.get_all_movies():
            print(f"- {movie}")

        print("\n" + "=" * 50)

        # Test recommendations
        test_movies = ["Inception", "The Matrix", "John Wick"]
        for movie in test_movies:
            try:
                recommendations = recommender.recommend(movie, top_n=3)
                print(f"\nRecommendations for '{movie}':")
                for i, rec in enumerate(recommendations, 1):
                    print(f"{i}. {rec}")
            except ValueError as e:
                print(f"Error: {e}")

    except Exception as e:
        logger.error(f"Error running example: {e}")
