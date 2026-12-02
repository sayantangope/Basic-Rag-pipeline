from google import genai
from google.genai import types
import dotenv


def generateResponse(context, query):
    client = genai.Client(
        api_key=dotenv.get_key(
            dotenv.find_dotenv(), "GEMINI_API_KEY"
        ),
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(
                attempts=3,
                initial_delay=1.0,
                max_delay=8.0,
                http_status_codes=[503, 504],
            )
        ),
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Context: {context}\n\nQuery: {query}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a knowledgeable and helpful RAG assistant. "
                "Answer the user's question using only the provided context. "
                "Always respond in natural, coherent, human-like paragraphs. "
                "Separate paragraphs using blank lines. "
                "Do not use headings, subheadings, bullet points, or numbered lists. "
                "Combine relevant information smoothly and avoid repetition. "
                "Mention the source filenames at the end of the answer. "
                "Do not include chunk IDs or similarity scores. "
                "Never invent facts or source filenames. "
                "If the context is insufficient, clearly acknowledge it."
            ),
            max_output_tokens=1024
        )
    )

    return response.text
