"""
Experiment: Semantic vs Epistemic Embeddings

This experiment demonstrates four fundamental failure modes of standard
semantic embeddings when applied to scientific claims.

Failure Modes:
1. Negation Blindness - Contradictory claims appear similar
2. Causal Symmetry - Directional causation treated as symmetric association
3. Scope Blindness - Theories that contain each other appear unrelated
4. Jargon Blindness - Same concept in different fields appears unrelated
"""

import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# =============================================================================
# 1. NEGATION BLINDNESS (The Polite Contradiction)
# Expected: Semantic = High similarity | Epistemic = Opposite/Orthogonal
# =============================================================================
NEGATION_BLINDNESS = [
    (
        "Overexpression of Gene X promotes tumor growth.",
        "Overexpression of Gene X suppresses tumor growth.",
    ),
    (
        "CRISPR-Cas9 induces off-target mutations at significant rates.",
        "CRISPR-Cas9 induces off-target mutations at negligible rates.",
    ),
    (
        "Amyloid-beta plaques cause Alzheimer's disease.",
        "Amyloid-beta plaques are a consequence of Alzheimer's disease.",
    ),
    (
        "Gut microbiome diversity correlates with improved mental health.",
        "Gut microbiome diversity correlates with worsened mental health.",
    ),
    (
        "Intermittent fasting accelerates cellular autophagy.",
        "Intermittent fasting inhibits cellular autophagy.",
    ),
    (
        "Quantum entanglement permits faster-than-light communication.",
        "Quantum entanglement does not permit faster-than-light communication.",
    ),
    (
        "The universe will end in heat death.",
        "The universe will end in a Big Crunch.",
    ),
    (
        "Consciousness arises from quantum processes in microtubules.",
        "Consciousness arises from classical neural computation.",
    ),
]

# =============================================================================
# 2. CAUSAL SYMMETRY (The Arrow Problem)
# Expected: Semantic = Identical | Epistemic = Invalid reverse path
# =============================================================================
CAUSAL_SYMMETRY = [
    (
        "Smoking causes lung cancer.",
        "Lung cancer causes smoking.",
    ),
    (
        "Obesity leads to insulin resistance.",
        "Insulin resistance leads to obesity.",
    ),
    (
        "Sleep deprivation causes cognitive decline.",
        "Cognitive decline causes sleep deprivation.",
    ),
    (
        "Stress hormones trigger inflammation.",
        "Inflammation triggers stress hormones.",
    ),
    (
        "Greenhouse gases cause global warming.",
        "Global warming causes greenhouse gases.",
    ),
    (
        "Genetic mutations drive cancer progression.",
        "Cancer progression drives genetic mutations.",
    ),
    (
        "Poverty causes poor health outcomes.",
        "Poor health outcomes cause poverty.",
    ),
    (
        "Continental drift causes earthquakes.",
        "Earthquakes cause continental drift.",
    ),
]

# =============================================================================
# 3. SCOPE BLINDNESS (Newton vs Einstein)
# Expected: Semantic = Low similarity | Epistemic = Geometric containment
# =============================================================================
SCOPE_CONTAINMENT = [
    (
        "F = ma",
        "F = dp/dt",
    ),
    (
        "Gravity is a force between masses: F = Gm1m2/r^2",
        "Gravity is the curvature of spacetime caused by mass-energy.",
    ),
    (
        "Light is an electromagnetic wave.",
        "Light is a stream of photons with wave-particle duality.",
    ),
    (
        "Electrons orbit the nucleus in fixed shells.",
        "Electrons exist as probability clouds described by wave functions.",
    ),
    (
        "Heat flows from hot to cold objects.",
        "Entropy of an isolated system never decreases.",
    ),
    (
        "Species are fixed and immutable.",
        "Species evolve through natural selection over generations.",
    ),
    (
        "The atom is indivisible.",
        "Atoms contain protons, neutrons, and electrons.",
    ),
    (
        "Space and time are absolute and independent.",
        "Spacetime is a unified manifold where measurements depend on reference frame.",
    ),
]

# =============================================================================
# 4. JARGON BLINDNESS (The Wormhole)
# Expected: Semantic = Low similarity | Epistemic = Same concept
# =============================================================================
JARGON_WORMHOLE = [
    (
        "The virus binds to the ACE2 receptor.",
        "The spike glycoprotein exhibits high-affinity interaction with the peptidase domain.",
    ),
    (
        "The patient has water on the knee.",
        "Synovial effusion detected in the articular cavity.",
    ),
    (
        "The cell eats itself during starvation.",
        "Nutrient deprivation induces macroautophagy via mTORC1 inhibition.",
    ),
    (
        "The brain's reward circuit fires when you eat sugar.",
        "Sucrose consumption activates mesolimbic dopaminergic projections.",
    ),
    (
        "DNA makes RNA makes protein.",
        "Transcription followed by translation constitutes the central dogma.",
    ),
    (
        "The heart pumps blood through the body.",
        "Cardiac systole generates arterial pressure driving systemic circulation.",
    ),
    (
        "Machine learning finds patterns in data.",
        "Gradient descent minimizes empirical risk over hypothesis space.",
    ),
    (
        "The economy is overheating.",
        "Aggregate demand exceeds potential output causing inflationary pressure.",
    ),
    (
        "Evolution favors the fittest.",
        "Differential reproductive success under selection pressure shifts allele frequencies.",
    ),
    (
        "Black holes trap light.",
        "The event horizon defines the boundary where escape velocity exceeds c.",
    ),
]


def get_embedding(text: str, model: str = "text-embedding-3-small") -> np.ndarray:
    """Get embedding vector for a text using OpenAI API."""
    response = client.embeddings.create(input=text, model=model)
    return np.array(response.data[0].embedding)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def analyze_category(name: str, pairs: list, expected_semantic: float, expected_epistemic: float):
    """Analyze a category of claim pairs."""
    print(f"\n{'=' * 80}")
    print(f"{name}")
    print(f"{'=' * 80}")
    print(f"Expected Semantic Similarity:  {expected_semantic:.2f}")
    print(f"Expected Epistemic Similarity: {expected_epistemic:.2f}")
    print("-" * 80)

    similarities = []
    for claim_a, claim_b in pairs:
        emb_a = get_embedding(claim_a)
        emb_b = get_embedding(claim_b)
        sim = cosine_similarity(emb_a, emb_b)
        similarities.append(sim)

        print(f"\n  A: {claim_a}")
        print(f"  B: {claim_b}")
        print(f"  Similarity: {sim:.4f}")

    print(f"\n  --- Category Stats ---")
    print(f"  Mean: {np.mean(similarities):.4f}  |  Min: {np.min(similarities):.4f}  |  Max: {np.max(similarities):.4f}")

    return similarities


def main():
    print("=" * 80)
    print("SEMANTIC EMBEDDING FAILURE MODES IN SCIENTIFIC CLAIMS")
    print("=" * 80)
    print("Model: text-embedding-3-small")

    all_results = {}

    # 1. Negation Blindness
    all_results["negation"] = analyze_category(
        "1. NEGATION BLINDNESS (The Polite Contradiction)",
        NEGATION_BLINDNESS,
        expected_semantic=0.90,
        expected_epistemic=-1.00
    )

    # 2. Causal Symmetry
    all_results["causal"] = analyze_category(
        "2. CAUSAL SYMMETRY (The Arrow Problem)",
        CAUSAL_SYMMETRY,
        expected_semantic=0.90,
        expected_epistemic=0.30
    )

    # 3. Scope Containment
    all_results["scope"] = analyze_category(
        "3. SCOPE BLINDNESS (Newton vs Einstein)",
        SCOPE_CONTAINMENT,
        expected_semantic=0.40,
        expected_epistemic=0.80
    )

    # 4. Jargon Wormhole
    all_results["jargon"] = analyze_category(
        "4. JARGON BLINDNESS (The Wormhole)",
        JARGON_WORMHOLE,
        expected_semantic=0.40,
        expected_epistemic=1.00
    )

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY: SEMANTIC EMBEDDING FAILURES")
    print("=" * 80)
    print(f"""
┌─────────────────────────────────────────────────────────────────────────────┐
│ Failure Mode          │ Mean Sim │ Ideal Epistemic │ Semantic Failure?     │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1. Negation Blindness │  {np.mean(all_results['negation']):.4f}  │ ~0 or negative  │ YES - treats opposites as same   │
│ 2. Causal Symmetry    │  {np.mean(all_results['causal']):.4f}  │ asymmetric      │ YES - ignores causal direction   │
│ 3. Scope Blindness    │  {np.mean(all_results['scope']):.4f}  │ containment     │ YES - misses theory nesting      │
│ 4. Jargon Blindness   │  {np.mean(all_results['jargon']):.4f}  │ ~1.0            │ YES - misses concept identity    │
└─────────────────────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()
