"""
Movie Recommendation System - Main Entry Point

This script provides a command-line interface for the movie recommendation system.
"""

import argparse
import sys
import logging
from typing import List, Optional
from src.recommendation import MovieRecommender


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class RecommendationCLI:
    """Command-line interface for the movie recommendation system."""

    def __init__(self, data_source: Optional[str] = None):
        """
        Initialize the CLI.

        Args:
            data_source (Optional[str]): Path to JSON file containing movie data.
        """
        self.recommender = None
        self.data_source = data_source
        self._initialize_recommender()

    def _initialize_recommender(self) -> None:
        """Initialize the movie recommender."""
        try:
            print("Loading movie data...")
            self.recommender = MovieRecommender(self.data_source)
            print("Building recommendation model...")
            print("System ready!")
        except Exception as e:
            logger.error(f"Failed to initialize recommender: {e}")
            print(f"Error: {e}")
            sys.exit(1)

    def list_movies(self) -> None:
        """Display all available movies."""
        movies = self.recommender.get_all_movies()
        print("\nAvailable Movies:")
        print("=" * 40)
        for i, movie in enumerate(movies, 1):
            print(f"{i}. {movie}")
        print()

    def get_recommendations(self, title: str, top_n: int = 3) -> None:
        """
        Get and display recommendations for a movie.

        Args:
            title (str): Movie title.
            top_n (int): Number of recommendations.
        """
        try:
            recommendations = self.recommender.recommend(title, top_n)
            print(f"\nRecommendations for '{title}':")
            print("=" * 40)
            for i, movie in enumerate(recommendations, 1):
                print(f"{i}. {movie}")
            print()
        except ValueError as e:
            print(f"Error: {e}")
            print("\nTry listing all movies with --list command.")
        except Exception as e:
            logger.error(f"Unexpected error getting recommendations: {e}")
            print(f"An unexpected error occurred: {e}")

    def get_movie_info(self, title: str) -> None:
        """
        Display detailed information about a movie.

        Args:
            title (str): Movie title.
        """
        try:
            info = self.recommender.get_movie_info(title)
            if info:
                print(f"\nMovie Information:")
                print("=" * 40)
                print(f"Title: {info['title']}")
                print(f"Description: {info['description']}")
                print()
            else:
                print(f"Movie '{title}' not found.")
        except Exception as e:
            logger.error(f"Error getting movie info: {e}")
            print(f"Error: {e}")

    def interactive_mode(self) -> None:
        """Run the system in interactive mode."""
        print("\n" + "=" * 50)
        print("Movie Recommendation System - Interactive Mode")
        print("=" * 50)
        print("Commands:")
        print("  'list' - Show all available movies")
        print("  'recommend <movie>' - Get recommendations")
        print("  'info <movie>' - Get movie information")
        print("  'quit' or 'exit' - Exit the program")
        print("=" * 50)

        while True:
            try:
                user_input = input("\n> ").strip()

                if not user_input:
                    continue

                # Parse commands
                if user_input.lower() in ["quit", "exit"]:
                    print("Goodbye!")
                    break
                elif user_input.lower() == "list":
                    self.list_movies()
                elif user_input.lower().startswith("recommend "):
                    movie_title = user_input[11:].strip()
                    if movie_title:
                        self.get_recommendations(movie_title)
                    else:
                        print("Please specify a movie title.")
                elif user_input.lower().startswith("info "):
                    movie_title = user_input[5:].strip()
                    if movie_title:
                        self.get_movie_info(movie_title)
                    else:
                        print("Please specify a movie title.")
                else:
                    print(
                        "Unknown command. Type 'list' to see movies or 'quit' to exit."
                    )

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                print(f"An error occurred: {e}")


def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(
        description="Movie Recommendation System - Get movie recommendations based on content similarity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --list                    # List all available movies
  %(prog)s --recommend Inception     # Get recommendations for Inception
  %(prog)s --info Matrix            # Get info about The Matrix
  %(prog)s --data custom.json       # Use custom movie data
  %(prog)s                          # Interactive mode
        """,
    )

    parser.add_argument(
        "--data", "-d", type=str, help="Path to JSON file containing movie data"
    )

    parser.add_argument(
        "--list", "-l", action="store_true", help="List all available movies"
    )

    parser.add_argument(
        "--recommend",
        "-r",
        type=str,
        help="Get recommendations for the specified movie",
    )

    parser.add_argument(
        "--info", "-i", type=str, help="Show information about the specified movie"
    )

    parser.add_argument(
        "--top-n",
        "-n",
        type=int,
        default=3,
        help="Number of recommendations to return (default: 3)",
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Initialize CLI
        cli = RecommendationCLI(args.data)

        # Execute commands
        if args.list:
            cli.list_movies()
        elif args.recommend:
            cli.get_recommendations(args.recommend, args.top_n)
        elif args.info:
            cli.get_movie_info(args.info)
        else:
            # Interactive mode
            cli.interactive_mode()

    except Exception as e:
        logger.error(f"Application error: {e}")
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
