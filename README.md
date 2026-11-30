# NLP Text Processing and Embedding

A beginner-friendly Jupyter Notebook that walks through the core steps of turning raw text into numerical features for machine learning. It uses a small, hand-written dataset of **30 college campus feedback sentences** labelled as positive or negative, and compares classic count-based methods with modern transformer embeddings.

## What This Project Covers

1. **Dataset creation** – 30 campus feedback sentences (library, WiFi, canteen, labs, classrooms, faculty, etc.) with `positive` / `negative` sentiment labels.
2. **Text preprocessing** – lowercasing, removing non-alphabetic characters, and normalizing whitespace.
3. **Tokenization** – splitting cleaned text into word tokens.
4. **Bag of Words (BoW)** – `CountVectorizer` with a vocabulary capped at 100 features.
5. **TF-IDF** – `TfidfVectorizer` both **with** and **without** IDF smoothing.
6. **IDF comparison** – side-by-side look at how smoothing changes IDF values.
7. **Transformer embeddings** – dense 384-dimensional sentence vectors using `all-MiniLM-L6-v2` from Sentence-Transformers.

## Tech Stack

- Python 3
- pandas
- re (regular expressions)
- scikit-learn
- sentence-transformers

## Getting Started

### Option 1: Google Colab (easiest)

Upload the notebook to [Google Colab](https://colab.research.google.com/) and run all cells. The first cell installs the dependencies.

### Option 2: Run locally

```bash
# Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install pandas scikit-learn sentence-transformers jupyter

# Launch the notebook
jupyter notebook NLP_Text_Processing_and_Embedding.ipynb
```

> The first run downloads the `all-MiniLM-L6-v2` model, so an internet connection is required.

## Notebook Walkthrough

| Step | Description | Output |
|------|-------------|--------|
| Dataset | Builds a DataFrame with `text` and `sentiment` columns | Shape `(30, 2)` |
| Cleaning | `clean_text()` lowercases and strips punctuation/numbers | `clean_text` column |
| Tokenization | Whitespace split on cleaned text | `tokens` column |
| Bag of Words | Word-count matrix | `(30, ≤100)` sparse matrix |
| TF-IDF (no smoothing) | `smooth_idf=False` | Weighted term matrix |
| TF-IDF (smoothing) | `smooth_idf=True` | Weighted term matrix |
| IDF comparison | Prints IDF values for the first 10 shared words | Console table |
| Embeddings | `SentenceTransformer("all-MiniLM-L6-v2")` | `(30, 384)` array |

## Key Concepts

- **Bag of Words** represents text by word counts and ignores word order.
- **TF-IDF** down-weights words that appear in many documents and highlights distinctive ones.
- **IDF smoothing** adds 1 to document counts so that no term gets a zero or undefined IDF.
- **Sentence embeddings** capture semantic meaning, so sentences with similar meaning end up close together in vector space, even without shared words.

## Project Structure

```
.
├── NLP_Text_Processing_and_Embedding.ipynb
└── README.md
```

## Possible Extensions

- Train a classifier (Logistic Regression, SVM, Naive Bayes) on BoW, TF-IDF, and embeddings, then compare accuracy.
- Add stop-word removal, stemming, or lemmatization.
- Compute cosine similarity between sentences to find similar feedback.
- Visualize embeddings with PCA or t-SNE.
- Scale up to a larger real-world dataset.

## License

This project is open source and available under the [MIT License](LICENSE).

## Author

**Your Name**
GitHub: [Smruthijha](https://github.com/smruthijha)
