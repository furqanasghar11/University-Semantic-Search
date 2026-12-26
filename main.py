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

# Store fictional university information
documents = [
    "The university offers BS Artificial Intelligence.",
    "Admissions open in January and August every year.",
    "Merit-based scholarships are available for students.",
    "The university provides hostel facilities for students.",
    "Students can pay tuition fees in installments.",
    "The university provides transport and bus services.",
    "The library is open from 8 AM to 8 PM.",
    "The university offers internship and career support.",
    "Students can participate in cricket and football.",
    "The university has modern computer and AI laboratories."
]


# Function to generate text embeddings
def get_embedding(text):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )

    return np.array(response.embeddings[0].values)


# Function to calculate cosine similarity
def cosine_similarity(vector1, vector2):

    return np.dot(vector1, vector2) / (
        np.linalg.norm(vector1) * np.linalg.norm(vector2)
    )


# Generate embeddings for all university documents
print("Generating document embeddings...")

document_embeddings = [
    get_embedding(doc) for doc in documents
]

print("Embeddings generated successfully!")

# Display welcome message
print("\nUniversity Semantic Search Engine")
print("Type 'exit' to close the program.\n")


# Run the search engine continuously
while True:

    # Get the user's search query
    query = input("Enter your question: ")

    # Exit the program
    if query.lower().strip() == "exit":
        print("Goodbye!")
        break

    # Skip empty queries
    if not query.strip():
        continue

    try:

        # Generate an embedding for the user query
        query_embedding = get_embedding(query)

        # Calculate similarity with all documents
        scores = [
            cosine_similarity(query_embedding, embedding)
            for embedding in document_embeddings
        ]

        # Sort scores and select the top 3 results
        top_indices = np.argsort(scores)[::-1][:3]

        # Display the most relevant results
        print("\nTop 3 Relevant Results:")

        for rank, index in enumerate(top_indices, start=1):

            print(f"\nResult {rank}: {documents[index]}")
            print(f"Similarity Score: {scores[index]:.4f}")

        print("-" * 60)

    # Handle API errors
    except Exception as e:
        print("Error:", e)