import unicodedata
from difflib import get_close_matches

STOPWORDS = frozenset({
    "i", "me", "my", "you", "your", "he", "she",
    "the", "a", "an", "is", "am", "are", "was",
    "were", "be", "to", "of", "in", "on", "for",
    "and", "it", "this", "that", "how", "what",
    "can", "could", "would", "should", "please",
    "want", "need", "do", "does", "did"
})


def tokenizer(text, vocabulary=None):
    text = unicodedata.normalize("NFKC", text).casefold()

    text = text.replace("’", "'")
    text = text.replace("can't", "can not")
    text = text.replace("won't", "will not")
    text = text.replace("n't", " not")

    tokens = []
    word = []

    for char in text:
        if char.isalnum():
            word.append(char)

        elif word:
            tokens.append("".join(word))
            word.clear()

    if word:
        tokens.append("".join(word))

    # Spelling correction
    if vocabulary:
        tokens = [
            correctSpelling(token, vocabulary)
            for token in tokens
        ]

    # Stopword removal
    return [
        token for token in tokens
        if token not in STOPWORDS
    ]


def correctSpelling(word, vocabulary):
    if word in vocabulary or len(word) < 4:
        return word

    matches = get_close_matches(
        word,
        vocabulary,
        n=1,
        cutoff=0.75
    )

    return matches[0] if matches else word