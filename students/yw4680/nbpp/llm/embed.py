"""Prompt representations for the LLM router."""
from __future__ import annotations

import numpy as np

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def embed_prompts(prompts, model_name=DEFAULT_ENCODER, batch_size=128):
    """Sentence embeddings (L2-normalised) of a list of prompt strings."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    emb = model.encode(list(prompts), batch_size=batch_size, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype(np.float32)


def tfidf_lsa(prompts, dim=64, fit_idx=None, seed=0):
    """Classical baseline representation: TF-IDF followed by truncated SVD."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    fit_idx = np.arange(len(prompts)) if fit_idx is None else fit_idx
    vec = TfidfVectorizer(max_features=50000, sublinear_tf=True)
    vec.fit([prompts[i] for i in fit_idx])
    T = vec.transform(prompts)
    svd = TruncatedSVD(n_components=dim, random_state=seed).fit(T[fit_idx])
    return svd.transform(T).astype(np.float32)


class ContextProjector:
    """PCA-whitening fitted on the offline split, rescaled so that
    E||x||^2 = target_sq_norm (12, the number of active binary features of a
    Forest Cover context, keeps the paper's weight initialisation sensible)."""

    def __init__(self, dim=64, target_sq_norm=12.0):
        self.dim, self.target_sq_norm = dim, target_sq_norm

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.components_ = Vt[:self.dim]
        self.scale_ = (S[:self.dim] / np.sqrt(len(X) - 1))
        return self

    def transform(self, X):
        Z = (X - self.mean_) @ self.components_.T / self.scale_
        return (Z * np.sqrt(self.target_sq_norm / self.dim)).astype(np.float64)
