import os
import json

from openai import AzureOpenAI
from pinecone import Pinecone, ServerlessSpec

# Environment variables
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2024-02-01",
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

# Embedding function
def get_embedding(text: str):
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

# Load dataset
with open("self_critique_loop_dataset.json", "r") as f:
    kb = json.load(f)

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "rag-index"

# Create index if not exists (assume trial cloud instance setup in Pinecone portal)
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1536,  # Dimension for text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")  # Adjust region as per your trial
    )

index = pc.Index(index_name)

# Prepare and upsert vectors
vectors = []
for entry in kb:
    emb = get_embedding(entry["text"])
    vectors.append({
        "id": entry["id"],
        "values": emb,
        "metadata": {"text": entry["text"]}
    })

index.upsert(vectors=vectors)
print(f"Indexed {len(vectors)} entries into Pinecone.")