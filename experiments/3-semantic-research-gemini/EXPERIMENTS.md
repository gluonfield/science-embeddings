# Epistemic Embedding Experiments

This document outlines the research plan to investigate whether "epistemic" properties (truth, negation, causality) can be disentangled from standard semantic embeddings.

Each experiment will be contained in its own subfolder within `experiments/3-semantic-research-gemini/`.

---

## 1. The Geometry of Negation (Linear Subspace Analysis)
**Folder:** `1-geometry-of-negation/`

*   **Hypothesis:** Negation is a consistent linear operation. $\vec{v}(\neg S) \approx \vec{v}(S) + \vec{n}$.
*   **Requirements:**
    *   **Data:** A dataset of 100+ scientific statements paired with their direct negations across at least 5 distinct domains (Physics, Bio, CS, etc.).
    *   **Analysis:**
        *   Compute difference vectors $\vec{d} = \vec{v}_{neg} - \vec{v}_{pos}$.
        *   Calculate Cosine Similarity of each $\vec{d}$ to the global mean difference vector.
        *   Perform PCA to check if "Truth" aligns with a principal component orthogonal to "Topic".
    *   **Success Criteria:**
        *   Mean cosine similarity of difference vectors > 0.6.
        *   Point-biserial correlation of PC-Truth axis > 0.8.
    *   **Output:** `negation_consistency_plot.png`, `pca_components.json`.

## 2. Causal Asymmetry Probe
**Folder:** `2-causal-asymmetry/`

*   **Hypothesis:** Embeddings encode causal direction latently, retrievable via a linear probe, despite symmetric cosine similarity.
*   **Requirements:**
    *   **Data:** 200 pairs of causal statements $(A \to B)$ and their reverse $(B \to A)$. Half valid, half invalid/reversed.
    *   **Analysis:**
        *   Train a Logistic Regression classifier on the vector difference $\phi(A) - \phi(B)$.
        *   Compare accuracy against a random baseline (50%).
    *   **Success Criteria:**
        *   Classifier accuracy on held-out test set > 85%.
    *   **Output:** `causal_accuracy_report.txt`, `confusion_matrix.png`.

## 3. Logical Holonomy (The Cycle Test)
**Folder:** `3-logical-holonomy/`

*   **Hypothesis:** The embedding space has "curvature" where logical operations (synonymy + negation) do not commute.
*   **Requirements:**
    *   **Data:** Triplets of (Statement $A$, Synonym $A'$, Negation $\neg A$).
    *   **Analysis:**
        *   Compute two paths:
            1.  Direct: $A \to \neg A$
            2.  Indirect: $A \to A' \to \neg A'$
        *   Measure Euclidean distance (gap) between the endpoints.
        *   Correlate gap size with "hallucination potential" (model confidence).
    *   **Success Criteria:**
        *   Demonstrate that Holonomy Error is non-zero and statistically significant compared to noise.
    *   **Output:** `holonomy_gap_distribution.png`.

## 4. Theory Containment (Scope & Hyperbolic Geometry)
**Folder:** `4-theory-containment/`

*   **Hypothesis:** Hierarchical scientific relationships (General vs. Specific) are better modeled in Hyperbolic space (Poincaré embeddings) than Euclidean space.
*   **Requirements:**
    *   **Data:** Pairs of (Theory, Limiting Case) e.g., (Relativity, Newtonian Mechanics).
    *   **Analysis:**
        *   Project Euclidean embeddings into the Poincaré ball.
        *   Measure distance to origin (norm) for General vs. Specific theories.
    *   **Success Criteria:**
        *   "General" theories have significantly smaller hyperbolic norms (closer to root/origin) than "Specific" cases.
    *   **Output:** `poincare_projection_plot.png`.

## 5. The Jargon Wormhole (Cross-Disciplinary Alignment)
**Folder:** `5-jargon-wormhole/`

*   **Hypothesis:** Concepts in different fields are linear rotations of each other.
*   **Requirements:**
    *   **Data:** Dictionary of cross-field synonyms (e.g., "Gradient Descent" $\leftrightarrow$ "Free Energy Minimization").
    *   **Analysis:**
        *   Use Procrustes Analysis (SVD) to find the optimal rotation matrix $R$ between Domain A and Domain B.
        *   Apply $R$ to unmapped terms in A to find candidates in B.
    *   **Success Criteria:**
        *   Precision@k of retrieving the correct cross-domain synonym after rotation > 40% (baseline < 5%).
    *   **Output:** `wormhole_candidates.csv`.