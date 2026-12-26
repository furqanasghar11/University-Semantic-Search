# University Semantic Search Engine

## Project Overview

A Python-based semantic search engine developed as part of Day 8 of my Generative AI Internship at Big Brains.

The project uses Google Gemini embeddings and cosine similarity to retrieve relevant university information based on the meaning of user queries rather than exact keyword matching.

## Features

- Text-to-vector conversion
- 3072-dimensional embeddings
- Cosine similarity calculation
- Semantic similarity comparison
- University knowledge base containing 10 sample documents
- Top 3 relevant search results
- Interactive command-line interface
- Secure API key management
- Exception handling

## Technologies Used

- Python
- Google Gemini Embedding API
- NumPy
- Python-dotenv

## Project Structure

- main.py — University semantic search engine
- experiment.py — Sentence similarity experiment
- requirements.txt — Required dependencies
- .gitignore — Protects sensitive files
- README.md — Project documentation

## Installation

1. Clone the repository.
2. Run `pip install -r requirements.txt`.
3. Create a `.env` file.
4. Add `GEMINI_API_KEY=your_api_key`.
5. Run `python main.py`.

## How It Works

1. Generate embeddings for university documents.
2. Accept a question from the user.
3. Convert the question into an embedding.
4. Calculate cosine similarity.
5. Rank the documents by relevance.
6. Display the top three results.

## Experimental Results

| Query | Best Match | Similarity Score |
|---|---|---:|
| I like developing software using Python. | I enjoy learning Python programming. | 0.8243 |
| How can I travel to campus? | The university provides transport and bus services. | 0.7299 |

## Learning Outcomes

- Understanding embeddings and vector representations
- Keyword search vs semantic search
- Generating embeddings using an API
- Calculating cosine similarity
- Understanding information retrieval in RAG systems

## Future Improvements

- Vector database integration
- Document upload support
- LLM-based answer generation
- Full RAG application

## Developer

Furqan Asghar