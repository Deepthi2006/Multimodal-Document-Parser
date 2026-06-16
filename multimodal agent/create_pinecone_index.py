from pinecone import Pinecone, ServerlessSpec
import os

API_KEY = os.getenv("PINECONE_API_KEY")

pc = Pinecone(api_key=API_KEY)

INDEX_NAME = "my-model-index"  # same as .env

# Create index only if not exists
if INDEX_NAME not in [i["name"] for i in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,  # text-embedding-3-small uses 1536
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print("Index created:", INDEX_NAME)
else:
    print("Index already exists:", INDEX_NAME)
