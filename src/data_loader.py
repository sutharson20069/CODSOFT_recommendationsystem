"""
Data loading utilities for the movie recommendation system.
"""

import json
from typing import Dict, List, Any, Optional
import pandas as pd


class DataLoader:
    """Handles loading and managing movie data from various sources."""

    DEFAULT_MOVIE_DATA = [
        {
            "title": "The Matrix",
            "description": "A computer hacker learns about the true nature of reality and his role in the war against its controllers.",
        },
        {
            "title": "John Wick",
            "description": "An ex-hitman comes out of retirement to track down the gangsters that took everything from him.",
        },
        {
            "title": "Avengers",
            "description": "Earth's mightiest heroes must come together to stop a global threat.",
        },
        {
            "title": "Interstellar",
            "description": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
        },
        {
            "title": "Inception",
            "description": "A thief who steals corporate secrets through dream-sharing is given a chance to erase his criminal record.",
        },
    ]

    @classmethod
    def load_default_data(cls) -> pd.DataFrame:
        """
        Load the default movie dataset.

        Returns:
            pd.DataFrame: DataFrame containing movie titles and descriptions.
        """
        return pd.DataFrame(cls.DEFAULT_MOVIE_DATA)

    @classmethod
    def load_from_json(cls, file_path: str) -> pd.DataFrame:
        """
        Load movie data from a JSON file.

        Args:
            file_path (str): Path to the JSON file containing movie data.

        Returns:
            pd.DataFrame: DataFrame containing movie data.

        Raises:
            FileNotFoundError: If the JSON file doesn't exist.
            json.JSONDecodeError: If the JSON file is malformed.
            ValueError: If the JSON structure is invalid.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            # Handle different JSON structures
            if isinstance(data, list):
                movies = data
            elif isinstance(data, dict) and "movies" in data:
                movies = data["movies"]
            else:
                raise ValueError(
                    "Invalid JSON structure. Expected a list or dict with 'movies' key."
                )

            # Validate movie data
            for movie in movies:
                if "title" not in movie or "description" not in movie:
                    raise ValueError(
                        "Each movie must have 'title' and 'description' fields."
                    )

            return pd.DataFrame(movies)

        except FileNotFoundError:
            raise FileNotFoundError(f"Movie data file not found: {file_path}")
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"Invalid JSON format in {file_path}: {e.msg}", e.doc, e.pos
            )

    @classmethod
    def validate_data(cls, df: pd.DataFrame) -> bool:
        """
        Validate the movie DataFrame.

        Args:
            df (pd.DataFrame): DataFrame to validate.

        Returns:
            bool: True if valid, False otherwise.
        """
        if df.empty:
            return False

        required_columns = ["title", "description"]
        return all(col in df.columns for col in required_columns)

    @classmethod
    def preprocess_data(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess the movie data.

        Args:
            df (pd.DataFrame): Raw movie data.

        Returns:
            pd.DataFrame: Preprocessed movie data.
        """
        # Make a copy to avoid modifying the original
        processed_df = df.copy()

        # Remove rows with missing values
        processed_df = processed_df.dropna(subset=["title", "description"])

        # Remove duplicates
        processed_df = processed_df.drop_duplicates(subset=["title"])

        # Ensure titles are strings
        processed_df["title"] = processed_df["title"].astype(str)

        # Ensure descriptions are strings
        processed_df["description"] = processed_df["description"].astype(str)

        # Reset index
        processed_df = processed_df.reset_index(drop=True)

        return processed_df
