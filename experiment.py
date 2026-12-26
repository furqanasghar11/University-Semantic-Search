# Import required libraries
import os
import numpy as np
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Retrieve the API key securely
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the Gemini API client
client = genai.Client(api_key=api_key)

# Create five sentences about different topics
sentences = [
    "I enjoy learning Python programming.",
    "Students attend university to get an education.",
    "Pizza is my favorite food.",
    "I enjoy playing cricket with my friends.",
    "I love traveling to different countries."
]

# Create three related sentences using different words
queries = [
    "I like developing software using Python.",
    "People go to college to gain knowledge.",
    "I enjoy visiting new places around the world."
]

# Function to generate an embedding
def get_embedding(text):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )

    # Convert embedding values into a NumPy array
    return np.array(response.embeddings[0].values)


# Function to calculate cosine similarity
def cosine_similarity(vector1, vector2):

    # Calculate similarity between two vectors
    return np.dot(vector1, vector2) / (
        np.linalg.norm(vector1) * np.linalg.norm(vector2)
    )


# Generate embeddings for the original sentences
sentence_embeddings = [
    get_embedding(sentence) for sentence in sentences
]

# Compare each query with all original sentences
for query in queries:

    print("\nQuery:", query)
    print("-" * 60)

    # Generate embedding for the query
    query_embedding = get_embedding(query)

    # Store similarity scores
    scores = []

    # Compare query with each original sentence
    for sentence, embedding in zip(sentences, sentence_embeddings):

        score = cosine_similarity(query_embedding, embedding)

        scores.append(score)

        # Display sentence and similarity score
        print(f"Score: {score:.4f} | {sentence}")

    # Find the index of the highest similarity score
    best_index = np.argmax(scores)

    # Display the most relevant sentence
    print("\nBest Match:", sentences[best_index])
    print(f"Similarity Score: {scores[best_index]:.4f}")