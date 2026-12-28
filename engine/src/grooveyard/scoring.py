"""Crate-fit vs. mix-next scoring, contrastive per-crate preference models, and holdout evaluation.

Design notes:
- Whole crates are NOT key-clustered (a DJ crate spans many keys across a set), so `score_crate_fit`
  deliberately omits Camelot key scoring (`key=None`) and uses a robust median/MAD-based tempo
  distribution that resists single BPM outliers. A crate that plays at several separate tempos is
  scored against the nearest one.
- Single-track Explore (`score_mix_next`) models harmonic & beatmatching mixability directly with
  smooth Camelot decay (`0.85 ** (d^2)`) and tight tempo matching (`sigma = 0.04`).
- `fit_contrastive_model` learns per-crate boundaries against explicit rejections, sibling crates,
  and background library tracks, falling back to a prototype-minus-repulsion scorer on cold start.
"""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from .music import camelot_distance, tempo_ratio, to_camelot

DESCRIPTOR_KEYS: tuple[str, ...] = (
    "energy",
    "crest_factor",
    "brightness",
    "flatness",
    "onset_density",
    "danceability",
    "mood_party",
    "mood_aggressive",
    "mood_relaxed",
    "voice_instrumental",
    "engagement",
)

K_NEAREST = 3
BPM_SPREAD_FLOOR = 6.0
BPM_GROUP_GAP = 2 * BPM_SPREAD_FLOOR  # neighbouring tempos further apart than this are separate groups
BPM_GROUP_MIN_SHARE = 0.15
MIX_NEXT_BPM_SIGMA = 0.04

COLISTEN_SHARE = 0.75  # tuned on the crate hold-out, research/evals/crate_signals.py
COLISTEN_DECAY = 0.75
COLISTEN_SEEDS = 8  # the tuning crates had about this many tracks to ask about

NEG_WEIGHT_REJECTED = 3.0
NEG_WEIGHT_SIBLING = 1.5
NEG_WEIGHT_BACKGROUND = 0.5
NEGATIVE_WEIGHTS: dict[str, float] = {
    "rejected": NEG_WEIGHT_REJECTED,
    "sibling_crate": NEG_WEIGHT_SIBLING,
    "background": NEG_WEIGHT_BACKGROUND,
}

DESC_FEATURE_SCALE = 0.30
BPM_FEATURE_SCALE = 0.35

CRATE_WEIGHTS: dict[str, float] = {
    "sound": 0.35,
    "contrastive": 0.35,
    "tempo": 0.12,
    "descriptor_fit": 0.08,
    "agreement": 0.10,
}

MIX_NEXT_WEIGHTS: dict[str, float] = {
    "sound": 0.45,
    "tempo": 0.22,
    "key": 0.18,
    "descriptor_fit": 0.05,
    "agreement": 0.10,
}


# ---------- helpers ----------
def _l2_normalize_1d(vec: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(np.asarray(vec, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(v))
    return (v / norm).astype(np.float32) if norm > 1e-9 else v


def _l2_normalize_2d(vecs: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-9, norms, 1.0)
    return (arr / safe).astype(np.float32)


def _sigmoid(z: float) -> float:
    zc = max(-30.0, min(30.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-zc))).astype(np.float64)


def descriptor_vector(descriptors: Mapping[str, float] | np.ndarray | None) -> np.ndarray:
    """Vectorise a descriptor dict in fixed `DESCRIPTOR_KEYS` order, filling missing values with 0.5."""
    n = len(DESCRIPTOR_KEYS)
    if descriptors is None:
        return np.full(n, 0.5, dtype=np.float32)
    if isinstance(descriptors, np.ndarray):
        arr = np.asarray(descriptors, dtype=np.float32).reshape(-1)
        if arr.size != n:
            raise ValueError(f"expected descriptor vector of length {n}, got {arr.size}")
        arr = np.where(np.isfinite(arr), arr, 0.5)
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    out = np.full(n, 0.5, dtype=np.float32)
    for i, k in enumerate(DESCRIPTOR_KEYS):
        val = descriptors.get(k)
        if val is None and k == "energy" and descriptors.get("rms_db") is not None:
            rms_db = float(descriptors["rms_db"])
            if math.isfinite(rms_db):
                val = (rms_db + 60.0) / 60.0
        if val is not None:
            fv = float(val)
            if math.isfinite(fv):
                out[i] = min(max(fv, 0.0), 1.0)
    return out


def build_feature_vector(
    vec: np.ndarray,
    descriptors: Mapping[str, float] | np.ndarray | None = None,
    bpm: float | None = None,
) -> np.ndarray:
    """Combine L2-normalised embedding + scaled centred descriptors + scaled log-BPM."""
    emb = _l2_normalize_1d(vec)
    desc = (descriptor_vector(descriptors) - 0.5) * DESC_FEATURE_SCALE
    if bpm is not None and math.isfinite(float(bpm)) and float(bpm) > 0:
        log_bpm = float(np.clip(math.log2(float(bpm) / 120.0), -1.5, 1.5)) * BPM_FEATURE_SCALE
    else:
        log_bpm = 0.0
    return np.concatenate([emb, desc.astype(np.float32), np.array([log_bpm], dtype=np.float32)])


def _as_feature_matrix(features: np.ndarray | Sequence[np.ndarray] | None) -> np.ndarray | None:
    if features is None:
        return None
    if isinstance(features, np.ndarray):
        if features.size == 0:
            return None
        arr = features.astype(np.float32, copy=False)
        return arr[None, :] if arr.ndim == 1 else arr
    items = [np.asarray(f, dtype=np.float32).reshape(-1) for f in features]
    if not items:
        return None
    return np.stack(items).astype(np.float32, copy=False)


# ---------- contrastive per-crate model ----------
@dataclass
class ContrastiveModel:
    """Per-crate preference classifier separating crate tracks from rejections, sibling crates, and background."""

    mode: str  # "logistic" | "prototype"
    n_pos: int
    n_neg: int
    feature_dim: int
    clf: Any | None = None
    weights: np.ndarray | None = None
    bias: float = 0.0
    scale: float = 1.0

    def predict_proba(self, feature: np.ndarray) -> float:
        x = np.nan_to_num(np.asarray(feature, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if x.size != self.feature_dim:
            raise ValueError(f"feature dim {x.size} does not match model dim {self.feature_dim}")
        if self.mode == "logistic" and self.clf is not None:
            return float(np.clip(self.clf.predict_proba(x[None, :])[0, 1], 0.0, 1.0))
        if self.weights is not None:
            logit = self.scale * (float(x @ self.weights) + self.bias)
            return float(np.clip(_sigmoid(logit), 0.0, 1.0))
        return 0.5

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if X.shape[1] != self.feature_dim:
            raise ValueError(f"feature dim {X.shape[1]} does not match model dim {self.feature_dim}")
        if self.mode == "logistic" and self.clf is not None:
            return np.clip(self.clf.predict_proba(X)[:, 1], 0.0, 1.0)
        if self.weights is not None:
            logits = self.scale * (X @ self.weights + self.bias)
            return np.clip(_sigmoid_arr(logits), 0.0, 1.0)
        return np.full(X.shape[0], 0.5, dtype=np.float64)


def _resolve_neg_weights(n: int, weights: np.ndarray | Sequence[float | str] | None) -> np.ndarray:
    if weights is None:
        return np.ones(n, dtype=np.float64)
    resolved = []
    for w in weights:
        if isinstance(w, str):
            resolved.append(float(NEGATIVE_WEIGHTS.get(w, 1.0)))
        else:
            resolved.append(max(0.0, float(w)))
    arr = np.asarray(resolved, dtype=np.float64)
    if arr.size != n:
        raise ValueError(f"neg_weights length {arr.size} does not match neg_features length {n}")
    return arr


def fit_contrastive_model(
    pos_features: np.ndarray | Sequence[np.ndarray],
    neg_features: np.ndarray | Sequence[np.ndarray] | None = None,
    neg_weights: np.ndarray | Sequence[float | str] | None = None,
    *,
    rejected: np.ndarray | Sequence[np.ndarray] | None = None,
    sibling_crate: np.ndarray | Sequence[np.ndarray] | None = None,
    background: np.ndarray | Sequence[np.ndarray] | None = None,
    pos_weights: np.ndarray | Sequence[float] | None = None,
    C: float = 0.5,
    repulsion_alpha: float = 0.5,
) -> ContrastiveModel | None:
    """Fit a per-crate contrastive scorer from positive and weighted negative feature vectors.

    Negative weights default to:
      - `rejected`:      3.0
      - `sibling_crate`: 1.5
      - `background`:    0.5

    Returns `None` when either positives or negatives are empty.
    Uses regularised LogisticRegression when `len(pos) >= 3` and `len(neg) >= 3`, and falls back
    to a regularised prototype-minus-repulsion scorer (`pos_centroid - alpha * neg_centroid`) on
    cold start.
    """
    P = _as_feature_matrix(pos_features)
    if P is None or P.shape[0] == 0:
        return None
    P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    feat_dim = P.shape[1]

    neg_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []

    N_direct = _as_feature_matrix(neg_features)
    if N_direct is not None and N_direct.shape[0] > 0:
        neg_blocks.append(N_direct)
        w_blocks.append(_resolve_neg_weights(N_direct.shape[0], neg_weights))

    for bucket, weight in (
        (rejected, NEG_WEIGHT_REJECTED),
        (sibling_crate, NEG_WEIGHT_SIBLING),
        (background, NEG_WEIGHT_BACKGROUND),
    ):
        B = _as_feature_matrix(bucket)
        if B is not None and B.shape[0] > 0:
            neg_blocks.append(B)
            w_blocks.append(np.full(B.shape[0], weight, dtype=np.float64))

    if not neg_blocks:
        return None

    N = np.nan_to_num(np.vstack(neg_blocks), nan=0.0, posinf=0.0, neginf=0.0)
    if N.shape[1] != feat_dim:
        raise ValueError(f"negative feature dim {N.shape[1]} does not match positive dim {feat_dim}")
    w_neg = np.concatenate(w_blocks)
    w_pos = (
        np.ones(P.shape[0], dtype=np.float64)
        if pos_weights is None
        else np.asarray(pos_weights, dtype=np.float64)
    )
    if w_pos.size != P.shape[0]:
        raise ValueError(f"pos_weights length {w_pos.size} does not match pos_features length {P.shape[0]}")

    n_pos, n_neg = P.shape[0], N.shape[0]
    if n_pos >= 3 and n_neg >= 3:
        X = np.vstack([P, N]).astype(np.float64)
        y = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
        sw = np.concatenate([w_pos, w_neg])
        clf = LogisticRegression(C=C, max_iter=300, class_weight="balanced")
        clf.fit(X, y, sample_weight=sw)
        return ContrastiveModel(mode="logistic", n_pos=n_pos, n_neg=n_neg, feature_dim=feat_dim, clf=clf)

    # Cold start: regularised prototype-minus-repulsion scorer mapped through a midpoint-centred sigmoid.
    pos_w_sum = float(w_pos.sum())
    neg_w_sum = float(w_neg.sum())
    pos_centroid = (
        np.average(P.astype(np.float64), axis=0, weights=w_pos) if pos_w_sum > 0 else P.mean(axis=0, dtype=np.float64)
    )
    neg_centroid = (
        np.average(N.astype(np.float64), axis=0, weights=w_neg) if neg_w_sum > 0 else N.mean(axis=0, dtype=np.float64)
    )
    direction = (pos_centroid - repulsion_alpha * neg_centroid).astype(np.float32)
    pos_proj = float(pos_centroid @ direction)
    neg_proj = float(neg_centroid @ direction)
    bias = -0.5 * (pos_proj + neg_proj)
    dir_norm = float(np.linalg.norm(direction))
    scale = 4.0 / max(dir_norm, 0.25)
    return ContrastiveModel(
        mode="prototype",
        n_pos=n_pos,
        n_neg=n_neg,
        feature_dim=feat_dim,
        weights=direction,
        bias=bias,
        scale=scale,
    )


# ---------- profiles & closeness ----------
@dataclass
class CrateProfile:
    vecs: np.ndarray  # N x 1280 (L2-normalised)
    descriptors: np.ndarray | None  # N x D or None
    bpms: list[float]
    bpm_median: float | None
    bpm_spread: float | None
    keys: list[str]
    lo: float
    hi: float
    contrastive_model: ContrastiveModel | None = None
    descriptor_mask: np.ndarray | None = None  # bool[D]: keys actually observed in crate
    bpm_groups: list[tuple[float, float]] | None = None  # (median, spread) per tempo the crate plays at


def closeness(vecs: np.ndarray, others: np.ndarray, k_nearest: int = K_NEAREST) -> np.ndarray:
    """Mean cosine similarity of each row of `others` to its `k_nearest` closest rows in `vecs`."""
    O = _l2_normalize_2d(others)
    if O.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    V = _l2_normalize_2d(vecs)
    S = V @ O.T
    k = max(1, min(int(k_nearest), V.shape[0]))
    return np.sort(S, axis=0)[-k:].mean(axis=0)


def _robust_bpm_stats(bpms: Sequence[float | None]) -> tuple[list[float], float | None, float | None]:
    clean = [float(b) for b in bpms if b is not None and math.isfinite(float(b)) and float(b) > 0]
    if not clean:
        return [], None, None
    arr = np.asarray(clean, dtype=np.float64)
    med = float(np.median(arr))
    mad_sigma = 1.4826 * float(np.median(np.abs(arr - med)))
    q25, q75 = np.percentile(arr, [25, 75])
    iqr_sigma = float(q75 - q25) / 1.349
    # MAD has a 50% breakdown point (resists single outliers even on small crates);
    # fall back to IQR only when MAD collapses to 0 from repeated BPMs.
    robust_sigma = mad_sigma if mad_sigma > 0 else iqr_sigma
    spread = max(BPM_SPREAD_FLOOR, robust_sigma)
    return clean, med, spread


def _bpm_groups(bpms: Sequence[float | None]) -> list[tuple[float, float]]:
    """(median, spread) for each separate tempo in a crate, e.g. 125 and 174 BPM.

    Tempos split where a wide gap leaves them unconnected. A group needs two tracks and a share of the
    crate, so a stray track does not open a tempo of its own. A crate without gaps stays one group.
    """
    clean, med, spread = _robust_bpm_stats(bpms)
    if med is None or spread is None:
        return []
    clean.sort()
    groups = [[clean[0]]]
    for prev, b in zip(clean, clean[1:]):
        if b - prev > BPM_GROUP_GAP:
            groups.append([])
        groups[-1].append(b)
    need = max(2, math.ceil(BPM_GROUP_MIN_SHARE * len(clean)))
    kept = [g for g in groups if len(g) >= need]
    if len(groups) == 1 or not kept:
        return [(med, spread)]
    out = []
    for g in kept:
        _, g_med, g_spread = _robust_bpm_stats(g)
        out.append((g_med, g_spread))
    return out


def _parse_profile_descriptors(
    descriptors: np.ndarray | Sequence[Mapping[str, float] | None] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if descriptors is None:
        return None, None
    if isinstance(descriptors, np.ndarray):
        if descriptors.size == 0:
            return None, None
        arr = descriptors.astype(np.float32, copy=False)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != len(DESCRIPTOR_KEYS):
            raise ValueError(f"expected descriptors width {len(DESCRIPTOR_KEYS)}, got {arr.shape[1]}")
        arr = np.clip(np.where(np.isfinite(arr), arr, 0.5), 0.0, 1.0).astype(np.float32)
        return arr, None

    rows: list[np.ndarray] = []
    mask = np.zeros(len(DESCRIPTOR_KEYS), dtype=bool)
    for item in descriptors:
        if not item:
            continue
        has_any = False
        for i, k in enumerate(DESCRIPTOR_KEYS):
            val = item.get(k)
            if val is None and k == "energy" and item.get("rms_db") is not None:
                val = item["rms_db"]
            if val is not None and math.isfinite(float(val)):
                mask[i] = True
                has_any = True
        if has_any:
            rows.append(descriptor_vector(item))
    if not rows:
        return None, None
    return np.stack(rows).astype(np.float32), (mask if mask.any() else None)


def build_profile(
    vecs: np.ndarray | Sequence[np.ndarray],
    bpms: Sequence[float | None],
    keys: Sequence[str | None],
    library_sample: np.ndarray | None = None,
    *,
    descriptors: np.ndarray | Sequence[Mapping[str, float] | None] | None = None,
    contrastive_model: ContrastiveModel | None = None,
) -> CrateProfile:
    """Build a library-calibrated `CrateProfile` from crate track embeddings and metadata."""
    V = _l2_normalize_2d(vecs)
    if V.shape[0] == 0:
        raise ValueError("build_profile requires at least one embedding")

    clean_bpms, bpm_median, bpm_spread = _robust_bpm_stats(bpms)
    clean_keys = [ck for k in keys if (ck := to_camelot(k))]

    if library_sample is not None and len(library_sample) >= 10:
        raw = closeness(V, library_sample)
        lo, hi = float(np.percentile(raw, 50)), float(np.percentile(raw, 99.5))
    else:
        lo, hi = 0.38, 0.80  # the same percentiles over 60 previews in 10 styles
    hi = max(hi, lo + 0.02)

    desc_mat, desc_mask = _parse_profile_descriptors(descriptors)
    return CrateProfile(
        vecs=V,
        descriptors=desc_mat,
        bpms=clean_bpms,
        bpm_median=bpm_median,
        bpm_spread=bpm_spread,
        keys=clean_keys,
        lo=lo,
        hi=hi,
        contrastive_model=contrastive_model,
        descriptor_mask=desc_mask,
        bpm_groups=_bpm_groups(bpms),
    )


# ---------- scoring ----------
def _descriptor_fit(profile: CrateProfile, descriptors: Mapping[str, float] | None) -> float | None:
    if profile.descriptors is None or profile.descriptors.shape[0] == 0 or not descriptors:
        return None
    cand_mask = np.zeros(len(DESCRIPTOR_KEYS), dtype=bool)
    for i, k in enumerate(DESCRIPTOR_KEYS):
        val = descriptors.get(k)
        if val is None and k == "energy" and descriptors.get("rms_db") is not None:
            val = descriptors["rms_db"]
        if val is not None and math.isfinite(float(val)):
            cand_mask[i] = True
    if not cand_mask.any():
        return None
    active = cand_mask & profile.descriptor_mask if profile.descriptor_mask is not None else cand_mask
    if not active.any():
        return None
    crate_mean = profile.descriptors.mean(axis=0)[active]
    cand_vec = descriptor_vector(descriptors)[active]
    mae = float(np.mean(np.abs(cand_vec - crate_mean)))
    return float(np.clip(1.0 - mae, 0.0, 1.0))


def _crate_tempo_score(profile: CrateProfile, bpm: float | None) -> float | None:
    if bpm is None or not math.isfinite(float(bpm)) or float(bpm) <= 0:
        return None
    if profile.bpm_median is None or profile.bpm_spread is None:
        return None
    groups = profile.bpm_groups or [(profile.bpm_median, profile.bpm_spread)]
    z = min(abs(float(bpm) * f - med) / spread for med, spread in groups for f in (1.0, 0.5, 2.0))
    return math.exp(-0.5 * z**2)


def _contrastive_score(
    profile: CrateProfile,
    vec: np.ndarray,
    descriptors: Mapping[str, float] | None,
    bpm: float | None,
) -> float | None:
    model = profile.contrastive_model
    if model is None:
        return None
    feat = build_feature_vector(vec, descriptors=descriptors, bpm=bpm)
    if feat.size == model.feature_dim:
        return model.predict_proba(feat)
    emb = _l2_normalize_1d(vec)
    if emb.size == model.feature_dim:
        return model.predict_proba(emb)
    raise ValueError(
        f"contrastive model expects dim {model.feature_dim}; got feature dim {feat.size} / emb dim {emb.size}"
    )


def _agreement_score(n_sources: int | None) -> float | None:
    if n_sources is None:
        return None
    return min(1.0, max(0.0, (n_sources - 1) / 2.0))


def _blend(parts: dict[str, float | None], base_weights: dict[str, float], neutral_keys: set[str]) -> float:
    weighted_sum = 0.0
    weight_total = 0.0
    for k, w in base_weights.items():
        v = parts.get(k)
        if v is not None:
            weighted_sum += w * v
            weight_total += w
        elif k in neutral_keys:
            weighted_sum += w * 0.5
            weight_total += w
    return weighted_sum / weight_total if weight_total > 0 else 0.0


def score_crate_fit(
    profile: CrateProfile,
    vec: np.ndarray,
    bpm: float | None,
    n_sources: int | None,
    *,
    descriptors: Mapping[str, float] | None = None,
) -> dict[str, float | None]:
    """Score how well a candidate fits a whole crate (no Camelot key penalty, outlier-resistant tempo)."""
    raw = float(closeness(profile.vecs, vec[None, :])[0])
    sound = float(np.clip((raw - profile.lo) / (profile.hi - profile.lo), 0.0, 1.0))
    tempo = _crate_tempo_score(profile, bpm)
    contrastive = _contrastive_score(profile, vec, descriptors, bpm)
    desc_fit = _descriptor_fit(profile, descriptors)
    agreement = _agreement_score(n_sources)

    parts: dict[str, float | None] = {
        "sound": sound,
        "contrastive": contrastive,
        "tempo": tempo,
        "descriptor_fit": desc_fit,
        "agreement": agreement,
    }
    neutral = {"tempo"} if profile.bpm_median is not None else set()
    value = _blend(parts, CRATE_WEIGHTS, neutral)
    return {
        "score": round(value, 4),
        "sound": round(sound, 4),
        "tempo": round(tempo, 4) if tempo is not None else None,
        "key": None,
        "agreement": round(agreement, 4) if agreement is not None else None,
        "contrastive": round(contrastive, 4) if contrastive is not None else None,
        "descriptor_fit": round(desc_fit, 4) if desc_fit is not None else None,
    }


def _camelot_compat(dist: int) -> float:
    """Smooth harmonic compatibility: 1.0 at dist 0, 0.85 at dist 1, smooth Gaussian decay for dist >= 2."""
    return float(0.85 ** (dist * dist))


def score_mix_next(
    seed_profile: CrateProfile,
    vec: np.ndarray,
    bpm: float | None,
    key: str | None,
    n_sources: int | None,
    *,
    descriptors: Mapping[str, float] | None = None,
) -> dict[str, float | None]:
    """Score single-track mix-next compatibility (Explore): smooth Camelot key + tight BPM + sound."""
    raw = float(closeness(seed_profile.vecs, vec[None, :])[0])
    sound = float(np.clip((raw - seed_profile.lo) / (seed_profile.hi - seed_profile.lo), 0.0, 1.0))

    tempo: float | None = None
    seed_bpm = seed_profile.bpm_median
    if bpm is not None and math.isfinite(float(bpm)) and float(bpm) > 0 and seed_bpm:
        ratio = tempo_ratio(float(bpm), seed_bpm)
        if ratio is not None:
            tempo = math.exp(-((ratio / MIX_NEXT_BPM_SIGMA) ** 2))

    keyfit: float | None = None
    cand_key = to_camelot(key)
    if cand_key and seed_profile.keys:
        compat = [
            _camelot_compat(d)
            for sk in seed_profile.keys
            if (d := camelot_distance(cand_key, sk)) is not None
        ]
        if compat:
            keyfit = float(sum(compat) / len(compat))

    desc_fit = _descriptor_fit(seed_profile, descriptors)
    agreement = _agreement_score(n_sources)

    parts: dict[str, float | None] = {
        "sound": sound,
        "tempo": tempo,
        "key": keyfit,
        "descriptor_fit": desc_fit,
        "agreement": agreement,
    }
    neutral: set[str] = set()
    if seed_bpm is not None:
        neutral.add("tempo")
    if seed_profile.keys:
        neutral.add("key")
    value = _blend(parts, MIX_NEXT_WEIGHTS, neutral)
    return {
        "score": round(value, 4),
        "sound": round(sound, 4),
        "tempo": round(tempo, 4) if tempo is not None else None,
        "key": round(keyfit, 4) if keyfit is not None else None,
        "agreement": round(agreement, 4) if agreement is not None else None,
        "contrastive": None,
        "descriptor_fit": round(desc_fit, 4) if desc_fit is not None else None,
    }


def _score_crate_batch(
    profile: CrateProfile,
    vecs: np.ndarray,
    bpms: Sequence[float | None],
    descriptors_list: Sequence[Mapping[str, float] | None],
) -> np.ndarray:
    """Fast vectorised equivalent of `score_crate_fit(..., n_sources=None)["score"]` for library ranking."""
    n = vecs.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    raw = closeness(profile.vecs, vecs)
    sounds = np.clip((raw - profile.lo) / (profile.hi - profile.lo), 0.0, 1.0).astype(np.float64)

    contrastive_arr: np.ndarray | None = None
    model = profile.contrastive_model
    if model is not None:
        feats = np.stack([build_feature_vector(vecs[i], descriptors_list[i], bpms[i]) for i in range(n)])
        if feats.shape[1] == model.feature_dim:
            contrastive_arr = model.predict_batch(feats)
        elif vecs.shape[1] == model.feature_dim:
            contrastive_arr = model.predict_batch(_l2_normalize_2d(vecs))
        else:
            raise ValueError(
                f"contrastive model expects dim {model.feature_dim}; got feature dim {feats.shape[1]}"
            )

    neutral = {"tempo"} if profile.bpm_median is not None else set()
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        parts: dict[str, float | None] = {
            "sound": float(sounds[i]),
            "contrastive": float(contrastive_arr[i]) if contrastive_arr is not None else None,
            "tempo": _crate_tempo_score(profile, bpms[i]),
            "descriptor_fit": _descriptor_fit(profile, descriptors_list[i]),
            "agreement": None,
        }
        scores[i] = round(_blend(parts, CRATE_WEIGHTS, neutral), 4)
    return scores


# ---------- co-listening & evaluation ----------
def vote_scale(n_seeds: int) -> float:
    """Bring votes gathered from more seeds back to the scale the co-listening weights were tuned on."""
    return min(1.0, COLISTEN_SEEDS / max(int(n_seeds), 1))


def colisten_score(votes: float) -> float:
    """0 for a track no source named, rising smoothly towards 1 with more co-listening votes."""
    n = max(0.0, float(votes))
    return float(1.0 - COLISTEN_DECAY**n)


def library_fit(fit: float, votes: float, *, colisten_share: float = COLISTEN_SHARE) -> float:
    """Blend crate/sound fit with co-listening votes for an owned library track."""
    return float((1.0 - colisten_share) * fit + colisten_share * colisten_score(votes))


def _round_votes(
    colisten_votes: Mapping[int, int] | Mapping[int, Mapping[int, int]] | None,
    train_ids: Sequence[int],
) -> dict[int, float]:
    if not colisten_votes:
        return {}
    first_val = next(iter(colisten_votes.values()))
    if isinstance(first_val, Mapping):
        totals: dict[int, float] = {}
        n_seeds = 0
        for sid in train_ids:
            sub = colisten_votes.get(sid)
            if isinstance(sub, Mapping):
                n_seeds += 1
                for cid, cnt in sub.items():
                    totals[int(cid)] = totals.get(int(cid), 0) + int(cnt)
        scale = vote_scale(n_seeds)
        return {cid: cnt * scale for cid, cnt in totals.items()}
    return {int(tid): int(cnt) for tid, cnt in colisten_votes.items()}  # type: ignore[arg-type]


def evaluate_holdout(
    owned_ids: Sequence[int],
    tracks: Mapping[int, Mapping[str, Any]],
    *,
    extra_crate_ids: Sequence[int] = (),
    rejected_ids: Sequence[int] = (),
    sibling_ids: Sequence[int] = (),
    colisten_votes: Mapping[int, int] | Mapping[int, Mapping[int, int]] | None = None,
    fraction: float = 0.2,
    top_n: int = 20,
    rounds: int = 5,
    seed: int = 0,
    use_contrastive: bool = True,
    max_background: int = 200,
    min_owned: int = 5,
    min_library: int = 20,
) -> dict[str, Any]:
    """Hide a fraction of a crate's owned tracks and measure where the full ranking puts them.

    Supports both pure profile + contrastive scoring and cached co-listening votes.
    `colisten_votes` may be either:
      - per-seed `{seed_track_id: {candidate_track_id: vote_count}}` (leakage-free: only votes from
        non-hidden crate tracks are summed per round), or
      - flat `{candidate_track_id: vote_count}`.
    """
    owned = [t for t in dict.fromkeys(owned_ids) if t in tracks and tracks[t].get("vec") is not None]
    owned_set = set(owned)
    extras = [
        t
        for t in dict.fromkeys(extra_crate_ids)
        if t not in owned_set and t in tracks and tracks[t].get("vec") is not None
    ]
    lib_ids = [
        tid
        for tid, info in tracks.items()
        if info.get("vec") is not None and info.get("owned", True)
    ]

    if len(owned) < min_owned or len(lib_ids) < min_library:
        return {
            "error": (
                f"need {min_owned}+ analysed owned crate tracks and {min_library}+ analysed library tracks "
                f"(have {len(owned)}, {len(lib_ids)})"
            )
        }

    rng = random.Random(seed)
    sample_ids = rng.sample(lib_ids, 1500) if len(lib_ids) > 1500 else lib_ids
    lib_sample = np.stack([_l2_normalize_1d(tracks[t]["vec"]) for t in sample_ids])
    hits = 0
    ranks: list[int] = []
    pool_sizes: list[int] = []
    n_hidden = 0
    used_contrastive = False
    has_colisten = bool(colisten_votes)

    for _ in range(rounds):
        k_hide = max(1, round(len(owned) * fraction))
        hidden = set(rng.sample(owned, min(k_hide, len(owned) - 1)))
        train_ids = [t for t in owned + extras if t not in hidden]
        train_set = set(train_ids)
        pool_ids = [t for t in lib_ids if t not in (owned_set - hidden)]

        train_vecs = np.stack([_l2_normalize_1d(tracks[t]["vec"]) for t in train_ids])
        train_bpms = [tracks[t].get("bpm") for t in train_ids]
        train_keys = [tracks[t].get("key") for t in train_ids]
        train_descs = [tracks[t].get("descriptors") for t in train_ids]

        model: ContrastiveModel | None = None
        if use_contrastive:
            pos_f = [build_feature_vector(tracks[t]["vec"], tracks[t].get("descriptors"), tracks[t].get("bpm")) for t in train_ids]
            rej_ids = [t for t in dict.fromkeys(rejected_ids) if t not in train_set and t in tracks and tracks[t].get("vec") is not None]
            rej_set = set(rej_ids)
            sib_ids = [
                t
                for t in dict.fromkeys(sibling_ids)
                if t not in train_set and t not in rej_set and t in tracks and tracks[t].get("vec") is not None
            ]
            sib_set = set(sib_ids)
            bg_candidates = [t for t in pool_ids if t not in rej_set and t not in sib_set]
            bg_ids = rng.sample(bg_candidates, min(max_background, len(bg_candidates))) if bg_candidates else []

            rej_f = [build_feature_vector(tracks[t]["vec"], tracks[t].get("descriptors"), tracks[t].get("bpm")) for t in rej_ids]
            sib_f = [build_feature_vector(tracks[t]["vec"], tracks[t].get("descriptors"), tracks[t].get("bpm")) for t in sib_ids]
            bg_f = [build_feature_vector(tracks[t]["vec"], tracks[t].get("descriptors"), tracks[t].get("bpm")) for t in bg_ids]
            model = fit_contrastive_model(pos_f, rejected=rej_f, sibling_crate=sib_f, background=bg_f)
            if model is not None:
                used_contrastive = True

        prof = build_profile(
            train_vecs,
            train_bpms,
            train_keys,
            lib_sample,
            descriptors=train_descs,
            contrastive_model=model,
        )

        pool_vecs = np.stack([_l2_normalize_1d(tracks[t]["vec"]) for t in pool_ids])
        pool_bpms = [tracks[t].get("bpm") for t in pool_ids]
        pool_descs = [tracks[t].get("descriptors") for t in pool_ids]
        base_scores = _score_crate_batch(prof, pool_vecs, pool_bpms, pool_descs)

        votes = _round_votes(colisten_votes, train_ids) if has_colisten else {}
        if has_colisten:
            final_scores = [library_fit(float(base_scores[i]), votes.get(pool_ids[i], 0)) for i in range(len(pool_ids))]
        else:
            final_scores = [float(s) for s in base_scores]

        scored = sorted(zip(final_scores, pool_ids), key=lambda pair: (-pair[0], pair[1]))
        order = {tid: i for i, (_, tid) in enumerate(scored)}
        for h in hidden:
            ranks.append(order[h] + 1)
            hits += int(order[h] < top_n)
        n_hidden += len(hidden)
        pool_sizes.append(len(pool_ids))

    avg_pool = sum(pool_sizes) / len(pool_sizes)
    return {
        "hidden": n_hidden,
        "pool": round(avg_pool),
        f"hit_rate_top{top_n}": round(hits / n_hidden, 3),
        f"random_top{top_n}": round(top_n / avg_pool, 3),
        "median_rank": int(np.median(ranks)),
        "used_colisten": has_colisten,
        "used_contrastive": used_contrastive,
    }
