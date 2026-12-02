from pathlib import Path


def loadDocuments():
    try:
        data_path = Path(__file__).resolve().parent / "data"

        documents = []

        for file in data_path.glob("*.txt"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({
                    "source": file.name,
                    "text": f.read()
                })

        return documents

    except Exception as e:
        print(f"Error loading documents: {e}")
        raise
