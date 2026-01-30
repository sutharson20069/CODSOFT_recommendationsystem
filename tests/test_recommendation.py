"""
Unit tests for the movie recommendation system.
"""

import pytest
import pandas as pd
import numpy as np
import json
import tempfile
import os
from unittest.mock import patch, MagicMock

from src.recommendation import MovieRecommender
from src.data_loader import DataLoader


class TestDataLoader:
    """Test cases for DataLoader class."""

    def test_load_default_data(self):
        """Test loading default movie data."""
        df = DataLoader.load_default_data()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert "title" in df.columns
        assert "description" in df.columns
        assert "The Matrix" in df["title"].values

    def test_load_from_json_valid(self):
        """Test loading valid JSON data."""
        test_data = {
            "movies": [
                {"title": "Test Movie", "description": "A test movie description."}
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_data, f)
            temp_file = f.name

        try:
            df = DataLoader.load_from_json(temp_file)
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 1
            assert df.iloc[0]["title"] == "Test Movie"
        finally:
            os.unlink(temp_file)

    def test_load_from_json_invalid_structure(self):
        """Test loading JSON with invalid structure."""
        invalid_data = {"invalid": "structure"}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(invalid_data, f)
            temp_file = f.name

        try:
            with pytest.raises(ValueError, match="Invalid JSON structure"):
                DataLoader.load_from_json(temp_file)
        finally:
            os.unlink(temp_file)

    def test_load_from_json_missing_fields(self):
        """Test loading JSON with missing required fields."""
        test_data = {
            "movies": [
                {
                    "title": "Test Movie"
                    # Missing description field
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_data, f)
            temp_file = f.name

        try:
            with pytest.raises(
                ValueError, match="must have 'title' and 'description' fields"
            ):
                DataLoader.load_from_json(temp_file)
        finally:
            os.unlink(temp_file)

    def test_load_from_json_file_not_found(self):
        """Test loading from non-existent file."""
        with pytest.raises(FileNotFoundError):
            DataLoader.load_from_json("non_existent_file.json")

    def test_validate_data_valid(self):
        """Test validation of valid data."""
        df = pd.DataFrame(
            {"title": ["Movie 1", "Movie 2"], "description": ["Desc 1", "Desc 2"]}
        )
        assert DataLoader.validate_data(df) is True

    def test_validate_data_invalid(self):
        """Test validation of invalid data."""
        df = pd.DataFrame({"invalid_column": [1, 2, 3]})
        assert DataLoader.validate_data(df) is False

        df_empty = pd.DataFrame()
        assert DataLoader.validate_data(df_empty) is False

    def test_preprocess_data(self):
        """Test data preprocessing."""
        df = pd.DataFrame(
            {
                "title": ["Movie 1", "Movie 2", "Movie 2", None],  # Duplicate and null
                "description": ["Desc 1", "Desc 2", "Desc 2", "Desc 3"],  # Duplicate
            }
        )

        processed_df = DataLoader.preprocess_data(df)

        # Should remove null values and duplicates
        assert len(processed_df) == 2
        assert None not in processed_df["title"].values
        assert "title" in processed_df.columns
        assert "description" in processed_df.columns


class TestMovieRecommender:
    """Test cases for MovieRecommender class."""

    @pytest.fixture
    def recommender(self):
        """Create a MovieRecommender instance for testing."""
        return MovieRecommender()

    def test_initialization_default(self):
        """Test initialization with default data."""
        recommender = MovieRecommender()

        assert len(recommender.df) == 5
        assert "title" in recommender.df.columns
        assert "description" in recommender.df.columns
        assert recommender.tfidf_matrix is not None
        assert recommender.cosine_sim_matrix is not None

    def test_initialization_custom_data(self):
        """Test initialization with custom data."""
        test_data = {
            "movies": [
                {"title": "Custom Movie", "description": "A custom movie description."}
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_data, f)
            temp_file = f.name

        try:
            recommender = MovieRecommender(temp_file)
            assert len(recommender.df) == 1
            assert recommender.df.iloc[0]["title"] == "Custom Movie"
        finally:
            os.unlink(temp_file)

    def test_get_all_movies(self, recommender):
        """Test getting all movies."""
        movies = recommender.get_all_movies()

        assert isinstance(movies, list)
        assert len(movies) == 5
        assert "The Matrix" in movies
        assert "Inception" in movies

    def test_get_movie_info_existing(self, recommender):
        """Test getting info for existing movie."""
        info = recommender.get_movie_info("The Matrix")

        assert info is not None
        assert info["title"] == "The Matrix"
        assert "description" in info
        assert "hacker" in info["description"].lower()

    def test_get_movie_info_non_existing(self, recommender):
        """Test getting info for non-existing movie."""
        info = recommender.get_movie_info("Non Existing Movie")
        assert info is None

    def test_recommend_valid_movie(self, recommender):
        """Test recommending movies for valid input."""
        recommendations = recommender.recommend("Inception", top_n=3)

        assert isinstance(recommendations, list)
        assert len(recommendations) == 3
        assert "Inception" not in recommendations  # Should not recommend itself

    def test_recommend_case_insensitive(self, recommender):
        """Test that recommendations are case insensitive."""
        recommendations1 = recommender.recommend("inception")
        recommendations2 = recommender.recommend("INCEPTION")

        assert recommendations1 == recommendations2

    def test_recommend_non_existing_movie(self, recommender):
        """Test recommending for non-existing movie."""
        with pytest.raises(ValueError, match="not found in the dataset"):
            recommender.recommend("Non Existing Movie")

    def test_recommend_invalid_input_types(self, recommender):
        """Test recommending with invalid input types."""
        with pytest.raises(TypeError, match="Title must be a string"):
            recommender.recommend(123)

        with pytest.raises(ValueError, match="top_n must be a positive integer"):
            recommender.recommend("Inception", top_n=0)

        with pytest.raises(ValueError, match="top_n must be a positive integer"):
            recommender.recommend("Inception", top_n=-1)

    def test_add_movie_new(self, recommender):
        """Test adding a new movie."""
        initial_count = len(recommender.df)

        recommender.add_movie("New Movie", "A new movie description.")

        assert len(recommender.df) == initial_count + 1
        assert "New Movie" in recommender.df["title"].values

    def test_add_movie_duplicate(self, recommender):
        """Test adding a duplicate movie."""
        with pytest.raises(ValueError, match="already exists"):
            recommender.add_movie("The Matrix", "Duplicate description.")

    def test_add_movie_invalid_inputs(self, recommender):
        """Test adding movie with invalid inputs."""
        with pytest.raises(ValueError, match="cannot be empty"):
            recommender.add_movie("", "Description")

        with pytest.raises(ValueError, match="cannot be empty"):
            recommender.add_movie("Title", "")

    def test_add_movie_updates_model(self, recommender):
        """Test that adding movie updates the similarity model."""
        old_similarity_shape = recommender.cosine_sim_matrix.shape

        recommender.add_movie("New Movie", "A new movie description.")

        new_similarity_shape = recommender.cosine_sim_matrix.shape
        assert new_similarity_shape[0] == old_similarity_shape[0] + 1
        assert new_similarity_shape[1] == old_similarity_shape[1] + 1


class TestRecommendationCLI:
    """Test cases for CLI functionality."""

    @pytest.fixture
    def cli(self):
        """Create a CLI instance for testing."""
        return RecommendationCLI()

    def test_cli_initialization(self):
        """Test CLI initialization."""
        cli = RecommendationCLI()
        assert cli.recommender is not None
        assert len(cli.recommender.get_all_movies()) == 5

    @patch("builtins.input")
    def test_interactive_mode_commands(self, mock_input):
        """Test interactive mode command parsing."""
        # Simulate user commands
        mock_input.side_effect = ["list", "recommend Inception", "info Matrix", "quit"]

        cli = RecommendationCLI()

        # This should run without errors
        try:
            cli.interactive_mode()
        except StopIteration:
            pass  # Expected when mock_input runs out of values


class TestIntegration:
    """Integration tests for the complete system."""

    def test_end_to_end_workflow(self):
        """Test complete recommendation workflow."""
        # Create recommender
        recommender = MovieRecommender()

        # Test basic functionality
        movies = recommender.get_all_movies()
        assert len(movies) > 0

        # Get recommendations
        if len(movies) > 0:
            recommendations = recommender.recommend(movies[0], top_n=2)
            assert len(recommendations) == 2

            # Verify recommended movies exist in dataset
            for rec in recommendations:
                assert rec in movies

    def test_custom_json_data_workflow(self):
        """Test workflow with custom JSON data."""
        test_data = {
            "movies": [
                {
                    "title": "Action Movie",
                    "description": "An exciting action-packed adventure.",
                },
                {
                    "title": "Comedy Movie",
                    "description": "A hilarious comedy that will make you laugh.",
                },
                {
                    "title": "Drama Movie",
                    "description": "A dramatic story full of emotions.",
                },
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_data, f)
            temp_file = f.name

        try:
            # Test with custom data
            recommender = MovieRecommender(temp_file)

            movies = recommender.get_all_movies()
            assert len(movies) == 3
            assert "Action Movie" in movies

            # Test recommendations
            recommendations = recommender.recommend("Action Movie")
            assert len(recommendations) <= 2  # max 2 remaining movies
            assert "Action Movie" not in recommendations

        finally:
            os.unlink(temp_file)


# Test data for edge cases
class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_single_movie_dataset(self):
        """Test recommendation system with single movie."""
        test_data = {
            "movies": [
                {"title": "Only Movie", "description": "The only movie in the dataset."}
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_data, f)
            temp_file = f.name

        try:
            recommender = MovieRecommender(temp_file)

            # Should be able to initialize
            assert len(recommender.get_all_movies()) == 1

            # Recommendation should return empty list since no other movies
            recommendations = recommender.recommend("Only Movie")
            assert recommendations == []

        finally:
            os.unlink(temp_file)

    def test_empty_dataset(self):
        """Test with empty dataset."""
        test_data = {"movies": []}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_data, f)
            temp_file = f.name

        try:
            with pytest.raises(ValueError):
                MovieRecommender(temp_file)
        finally:
            os.unlink(temp_file)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
