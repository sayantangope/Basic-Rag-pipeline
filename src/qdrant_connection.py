import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient


load_dotenv()

client = QdrantClient(
    url=os.environ["QDRANT_URL"],
    port=int(os.environ["QDRANT_PORT"]),
)
