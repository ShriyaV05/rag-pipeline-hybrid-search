"""Unit tests for embedding providers."""

import numpy as np
import pytest

from src.embeddings import LocalHashEmbeddingProvider


def test_local_hash_embedding_shape_norm_and_determinism():
    embedder = LocalHashEmbeddingProvider(dimension=256)
    texts = [
        "Dinner reimbursement limit in Tier 1 cities is $65",
        "Dinner reimbursement limit for London travel is $65",
        "Kubernetes canary deployments shift traffic 10% to 100%",
    ]
    vecs_1 = embedder.embed_texts(texts)
    vecs_2 = embedder.embed_texts(texts)

    assert vecs_1.shape == (3, 256)
    assert np.allclose(vecs_1, vecs_2)
    norms = np.linalg.norm(vecs_1, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Similar texts should score higher than unrelated technical text.
    sim_related = float(vecs_1[0] @ vecs_1[1])
    sim_unrelated = float(vecs_1[0] @ vecs_1[2])
    assert sim_related > sim_unrelated


def test_local_hash_empty_inputs():
    embedder = LocalHashEmbeddingProvider(dimension=128)
    empty = embedder.embed_texts([])
    assert empty.shape == (0, 128)
    with pytest.raises(ValueError):
        embedder.embed_query("   ")
