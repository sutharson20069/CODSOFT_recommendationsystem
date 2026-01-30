# Movie Recommendation System

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Pandas](https://img.shields.io/badge/pandas-1.3%2B-blue)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-0.24%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Version](https://img.shields.io/badge/version-1.0.0-orange)

A content-based movie recommendation system using TF-IDF vectorization and cosine similarity. This project demonstrates natural language processing techniques for building intelligent recommendation engines.

## Features

✅ **Content-Based Filtering**: Uses movie descriptions to find similar content
✅ **TF-IDF Vectorization**: Transforms text data into numerical features
✅ **Cosine Similarity**: Measures similarity between movie descriptions
✅ **Error Handling**: Robust error management for edge cases
✅ **Type Hints**: Full type annotation for better code maintainability
✅ **Modular Design**: Clean separation of concerns
✅ **Unit Tests**: Comprehensive test coverage
✅ **Easy to Use**: Simple API for getting recommendations

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Install from source

```bash
# Clone the repository
git clone https://github.com/sutharson20069/CODSOFT_recommendationsystem.git
cd CODSOFT_recommendationsystem

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from src.recommendation import MovieRecommender

# Initialize the recommender
recommender = MovieRecommender()

# Get recommendations for a movie
recommendations = recommender.recommend("Inception", top_n=3)
print(f"Recommendations for 'Inception': {recommendations}")
```

### Command Line Interface

```bash
# Run the recommendation system
python main.py

# Output:
# Loading movie data...
# Building recommendation model...
# Recommendations for 'Inception':
# 1. The Matrix
# 2. Interstellar
# 3. John Wick
```

### Available Movies

The system includes the following movies:
- The Matrix
- John Wick
- Avengers
- Interstellar
- Inception

## Project Structure

```
CODSOFT_recommendationsystem/
├── src/
│   ├── __init__.py           # Package initialization
│   ├── recommendation.py     # Core recommendation engine
│   └── data_loader.py        # Data loading utilities
├── tests/
│   ├── __init__.py           # Test package
│   └── test_recommendation.py # Unit tests
├── data/
│   └── movies.json           # Movie dataset (optional)
├── main.py                   # Entry point
├── requirements.txt          # Dependencies
├── .gitignore               # Git ignore file
├── LICENSE                  # MIT License
└── README.md               # Documentation
```

## How It Works

1. **Data Loading**: Movie data is loaded with titles and descriptions
2. **Text Preprocessing**: Descriptions are cleaned and processed
3. **TF-IDF Vectorization**: Text descriptions are converted to numerical vectors
4. **Similarity Calculation**: Cosine similarity is computed between all movies
5. **Recommendation**: For a given movie, return the most similar movies

## API Reference

### MovieRecommender

#### `__init__(self)`

Initialize the recommendation system with default movie data.

#### `recommend(self, title: str, top_n: int = 3) -> List[str]`

Get movie recommendations based on a given title.

**Parameters:**
- `title` (str): The movie title to get recommendations for
- `top_n` (int): Number of recommendations to return (default: 3)

**Returns:**
- `List[str]`: List of recommended movie titles

**Raises:**
- `ValueError`: If the movie title is not found in the dataset

#### `get_all_movies(self) -> List[str]`

Get a list of all available movies in the dataset.

**Returns:**
- `List[str]`: List of all movie titles

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_recommendation.py
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

### Adding New Movies

To add new movies, extend the dataset in `src/data_loader.py` or load from an external JSON file:

```python
# Example JSON format
{
    "movies": [
        {
            "title": "New Movie",
            "description": "A thrilling adventure..."
        }
    ]
}
```

## Configuration

The system can be configured through environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `RECOMMENDATION_TOP_N` | `3` | Default number of recommendations |
| `RECOMMENDATION_MIN_SIMILARITY` | `0.1` | Minimum similarity threshold |
| `DEBUG` | `false` | Enable debug logging |

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add some feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a pull request

### Code Style

- Follow PEP 8 guidelines
- Use type hints for all functions
- Write docstrings for public methods
- Include tests for new features
- Keep functions small and focused

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [Pandas](https://pandas.pydata.org/) for data manipulation
- Uses [Scikit-learn](https://scikit-learn.org/) for machine learning algorithms
- Inspired by content-based filtering techniques in recommendation systems

## Author

**Sutharson** - [GitHub](https://github.com/sutharson20069) - sutharsonmohan@gmail.com

## Roadmap

- [x] Basic content-based recommendation system
- [x] TF-IDF vectorization
- [x] Cosine similarity calculation
- [x] Command line interface
- [x] Unit tests
- [ ] Support for external data sources
- [ ] Web API interface
- [ ] Collaborative filtering
- [ ] Performance optimization for large datasets
- [ ] User preference learning