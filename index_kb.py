
import os
import json
import glob
from openai import AzureOpenAI
from pinecone import Pinecone, ServerlessSpec

# Load environment variables (assume .env or set in environment)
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

# Find the correct JSON file (handles possible filename with space)
kb_files = glob.glob("self_critique_loop_dataset*.json")
if not kb_files:
    raise FileNotFoundError("No knowledge base JSON file found.")
with open(kb_files[0], "r") as f:
    kb = json.load(f)

# Initialize Pinecone (serverless, v3+)
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "rag-index"

# Create index if not exists (serverless)
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1536,  # Dimension for text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)

# Prepare and upsert vectors (using doc_id and answer_snippet as text)
vectors = []
for entry in kb:
    emb = get_embedding(entry["answer_snippet"])
    vectors.append({
        "id": entry["doc_id"],
        "values": emb,
        "metadata": {
            "text": entry["answer_snippet"],
            "question": entry.get("question", ""),
            "source": entry.get("source", ""),
            "confidence_indicator": entry.get("confidence_indicator", ""),
            "last_updated": entry.get("last_updated", "")
        }
    })

index.upsert(vectors=vectors)
print(f"Indexed {len(vectors)} entries into Pinecone from {kb_files[0]}.")