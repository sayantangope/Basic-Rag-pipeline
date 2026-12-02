from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def createEmbeddings(text):
    try :
        response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=1536
                )
            )
        
        return response.embeddings[0].values
    except Exception as e:
        print(f"An error occurred while creating embeddings: {e}")
        raise
