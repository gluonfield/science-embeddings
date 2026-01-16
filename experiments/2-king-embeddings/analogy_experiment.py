"""
Word Embedding Analogy Experiment: king - man + woman ≈ queen

This script tests whether OpenAI embeddings capture the classic
semantic relationship: king - man + woman should be close to queen.
"""

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def get_embedding(client: OpenAI, text: str, model: str = "text-embedding-3-small") -> np.ndarray:
    """Get embedding vector for a single word/text."""
    response = client.embeddings.create(input=[text], model=model)
    return np.array(response.data[0].embedding)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    client = OpenAI()

    # Words for the analogy test
    words = ["king", "man", "woman", "queen"]

    # Additional words to compare against
    comparison_words = [
        "queen", "princess", "monarch", "prince", "emperor",
        "empress", "duchess", "lord", "lady", "royalty",
        "throne", "crown", "ruler", "sovereign", "majesty"
    ]

    print("Fetching embeddings for analogy words...")
    embeddings = {word: get_embedding(client, word) for word in words}

    print("Fetching embeddings for comparison words...")
    comparison_embeddings = {
        word: get_embedding(client, word)
        for word in comparison_words if word not in embeddings
    }
    comparison_embeddings.update(embeddings)

    # Compute: king - man + woman
    analogy_vector = embeddings["king"] - embeddings["man"] + embeddings["woman"]

    print("\n" + "="*60)
    print("EXPERIMENT: king - man + woman ≈ ?")
    print("="*60)

    # Calculate similarities
    similarities = []
    for word, emb in comparison_embeddings.items():
        sim = cosine_similarity(analogy_vector, emb)
        similarities.append((word, sim))

    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 10 most similar words to (king - man + woman):")
    print("-" * 40)
    for i, (word, sim) in enumerate(similarities[:10], 1):
        marker = " ← TARGET" if word == "queen" else ""
        print(f"{i:2}. {word:12} : {sim:.4f}{marker}")

    # Direct comparisons
    print("\n" + "="*60)
    print("DIRECT SIMILARITY COMPARISONS")
    print("="*60)

    print(f"\nCosine similarity of (king - man + woman) to:")
    print(f"  queen  : {cosine_similarity(analogy_vector, embeddings['queen']):.4f}")
    print(f"  king   : {cosine_similarity(analogy_vector, embeddings['king']):.4f}")
    print(f"  man    : {cosine_similarity(analogy_vector, embeddings['man']):.4f}")
    print(f"  woman  : {cosine_similarity(analogy_vector, embeddings['woman']):.4f}")

    # Additional analysis: check the reverse analogy
    print("\n" + "="*60)
    print("REVERSE ANALOGY: queen - woman + man ≈ ?")
    print("="*60)

    reverse_vector = embeddings["queen"] - embeddings["woman"] + embeddings["man"]

    reverse_similarities = []
    for word, emb in comparison_embeddings.items():
        sim = cosine_similarity(reverse_vector, emb)
        reverse_similarities.append((word, sim))

    reverse_similarities.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 10 most similar words to (queen - woman + man):")
    print("-" * 40)
    for i, (word, sim) in enumerate(reverse_similarities[:10], 1):
        marker = " ← TARGET" if word == "king" else ""
        print(f"{i:2}. {word:12} : {sim:.4f}{marker}")


def analyze_embedding_structure():
    """Deeper analysis of why the analogy might not work well."""
    client = OpenAI()

    words = ["king", "queen", "man", "woman", "prince", "princess", "boy", "girl"]
    print("Fetching embeddings...")
    emb = {w: get_embedding(client, w) for w in words}

    print("\n" + "="*60)
    print("BASELINE SIMILARITIES")
    print("="*60)

    pairs = [
        ("king", "queen"),
        ("man", "woman"),
        ("king", "man"),
        ("queen", "woman"),
        ("prince", "princess"),
        ("boy", "girl"),
    ]

    print("\nDirect word similarities:")
    for w1, w2 in pairs:
        sim = cosine_similarity(emb[w1], emb[w2])
        print(f"  {w1:8} ↔ {w2:8} : {sim:.4f}")

    print("\n" + "="*60)
    print("VECTOR DIFFERENCES (gender direction)")
    print("="*60)

    # Check if gender direction is consistent
    gender_vectors = {
        "king→queen": emb["queen"] - emb["king"],
        "man→woman": emb["woman"] - emb["man"],
        "prince→princess": emb["princess"] - emb["prince"],
        "boy→girl": emb["girl"] - emb["boy"],
    }

    print("\nSimilarity between gender direction vectors:")
    names = list(gender_vectors.keys())
    for i, n1 in enumerate(names):
        for n2 in names[i+1:]:
            sim = cosine_similarity(gender_vectors[n1], gender_vectors[n2])
            print(f"  {n1:18} ↔ {n2:18} : {sim:.4f}")

    print("\n" + "="*60)
    print("THE CORE ISSUE")
    print("="*60)

    # The ideal analogy assumes: king - man = queen - woman (royalty component)
    # AND: man - woman = king - queen (gender component)

    royalty_from_male = emb["king"] - emb["man"]
    royalty_from_female = emb["queen"] - emb["woman"]
    royalty_consistency = cosine_similarity(royalty_from_male, royalty_from_female)

    gender_from_common = emb["man"] - emb["woman"]
    gender_from_royal = emb["king"] - emb["queen"]
    gender_consistency = cosine_similarity(gender_from_common, gender_from_royal)

    print(f"\nRoyalty direction consistency:")
    print(f"  (king-man) ↔ (queen-woman) : {royalty_consistency:.4f}")

    print(f"\nGender direction consistency:")
    print(f"  (man-woman) ↔ (king-queen) : {gender_consistency:.4f}")

    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    print("""
OpenAI embeddings are optimized for semantic similarity of
text passages, not word-level analogical reasoning.

Unlike Word2Vec (trained on word co-occurrence), these models
encode contextual meaning, making simple vector arithmetic
less effective for word analogies.
""")


if __name__ == "__main__":
    main()
    print("\n" + "#"*60)
    print("# ADDITIONAL ANALYSIS")
    print("#"*60)
    analyze_embedding_structure()
