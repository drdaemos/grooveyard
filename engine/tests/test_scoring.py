import math
from types import SimpleNamespace

import numpy as np
import pytest

from grooveyard import audio, config, scoring


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def _rvec(seed: int, dim: int = 1280) -> np.ndarray:
    return _unit(np.random.default_rng(seed).normal(size=dim))


# ---------- crate fit vs mix-next scoring ----------
def test_score_crate_fit_has_no_key_and_is_key_invariant():
    base = _rvec(1)
    vecs = np.stack([_unit(base + 0.25 * _rvec(10 + i)) for i in range(6)])
    sample = np.stack([_rvec(100 + i) for i in range(60)])
    cand = _unit(base + 0.25 * _rvec(99))

    p_same_key = scoring.build_profile(vecs, [124.0] * 6, ["8A"] * 6, sample)
    p_mixed_keys = scoring.build_profile(vecs, [124.0] * 6, ["1A", "4B", "7A", "10B", "2A", "12B"], sample)

    s1 = scoring.score_crate_fit(p_same_key, cand, 124.0, 2)
    s2 = scoring.score_crate_fit(p_mixed_keys, cand, 124.0, 2)

    assert s1["key"] is None
    assert s2["key"] is None
    assert s1 == s2
    assert s1["agreement"] == pytest.approx(0.5)
    assert scoring.score_crate_fit(p_same_key, cand, 124.0, None)["agreement"] is None


def test_score_crate_fit_tempo_resists_single_bpm_outlier():
    base = _rvec(2)
    vecs = np.stack([_unit(base + 0.2 * _rvec(20 + i)) for i in range(11)])
    bpms = [124.0] * 10 + [85.0]  # 10 tracks at 124 BPM + 1 outlier at 85 BPM
    sample = np.stack([_rvec(200 + i) for i in range(60)])
    prof = scoring.build_profile(vecs, bpms, [], sample)

    assert prof.bpm_median == pytest.approx(124.0)
    assert prof.bpm_spread == pytest.approx(scoring.BPM_SPREAD_FLOOR)

    cand = _unit(base + 0.2 * _rvec(99))
    at_median = scoring.score_crate_fit(prof, cand, 124.0, None)
    at_pitch = scoring.score_crate_fit(prof, cand, 128.0, None)
    at_outlier = scoring.score_crate_fit(prof, cand, 85.0, None)
    at_half = scoring.score_crate_fit(prof, cand, 62.0, None)
    at_double = scoring.score_crate_fit(prof, cand, 248.0, None)

    assert at_median["tempo"] == pytest.approx(1.0)
    assert at_half["tempo"] == pytest.approx(1.0)
    assert at_double["tempo"] == pytest.approx(1.0)
    assert at_pitch["tempo"] > 0.75
    assert at_outlier["tempo"] < 0.01
    assert at_median["score"] > at_pitch["score"] > at_outlier["score"]

    # A genuinely wide multi-tempo crate gets a wider spread automatically
    wide_bpms = [95, 100, 105, 110, 115, 120, 124, 126, 128, 130, 135]
    wide_prof = scoring.build_profile(vecs, wide_bpms, [], sample)
    assert wide_prof.bpm_spread > scoring.BPM_SPREAD_FLOOR
    assert scoring.score_crate_fit(wide_prof, cand, 105.0, None)["tempo"] > 0.5


def test_score_mix_next_rewards_camelot_and_tight_bpm():
    seed_vec = _rvec(3)
    sample = np.stack([_rvec(300 + i) for i in range(60)])
    seed_prof = scoring.build_profile(seed_vec[None, :], [124.0], ["8A"], sample)
    cand = _unit(seed_vec + 0.2 * _rvec(33))

    # Camelot distances: 0 (8A) > 1 (9A/7A/8B) > 2 (10A/9B) > 3 (11A) > 5 (1A) > 7 (2B)
    k0 = scoring.score_mix_next(seed_prof, cand, 124.0, "8A", None)
    k0_musical = scoring.score_mix_next(seed_prof, cand, 124.0, "Am", None)
    k1_adj = scoring.score_mix_next(seed_prof, cand, 124.0, "9A", None)
    k1_rel = scoring.score_mix_next(seed_prof, cand, 124.0, "8B", None)
    k2 = scoring.score_mix_next(seed_prof, cand, 124.0, "10A", None)
    k3 = scoring.score_mix_next(seed_prof, cand, 124.0, "11A", None)
    k5 = scoring.score_mix_next(seed_prof, cand, 124.0, "1A", None)
    k7 = scoring.score_mix_next(seed_prof, cand, 124.0, "2B", None)

    assert k0["key"] == pytest.approx(1.0)
    assert k0_musical["key"] == pytest.approx(1.0)
    assert k1_adj["key"] == pytest.approx(0.85)
    assert k1_rel["key"] == pytest.approx(0.85)
    assert 0.4 < k2["key"] < 0.85
    assert k0["key"] > k1_adj["key"] > k2["key"] > k3["key"] > k5["key"] > k7["key"]
    assert k0["score"] > k1_adj["score"] > k2["score"] > k7["score"]

    # Tight BPM (sigma = 0.04): exact match is 1.0, half/double match is 1.0, decays quickly past 4%
    t_exact = scoring.score_mix_next(seed_prof, cand, 124.0, "8A", None)
    t_half = scoring.score_mix_next(seed_prof, cand, 62.0, "8A", None)
    t_double = scoring.score_mix_next(seed_prof, cand, 248.0, "8A", None)
    t_close = scoring.score_mix_next(seed_prof, cand, 126.0, "8A", None)
    t_edge = scoring.score_mix_next(seed_prof, cand, 130.0, "8A", None)
    t_far = scoring.score_mix_next(seed_prof, cand, 140.0, "8A", None)

    assert t_exact["tempo"] == pytest.approx(1.0)
    assert t_half["tempo"] == pytest.approx(1.0)
    assert t_double["tempo"] == pytest.approx(1.0)
    assert t_exact["tempo"] > t_close["tempo"] > t_edge["tempo"] > t_far["tempo"]
    assert t_far["tempo"] < 0.01
    assert t_exact["score"] > t_close["score"] > t_far["score"]


# ---------- acoustic descriptors & Essentia heads ----------
def test_acoustic_descriptors_bounded_and_discriminative():
    sr = 22050
    t = np.arange(sr * 3) / sr
    rng = np.random.default_rng(7)

    silence = np.zeros(sr * 2, dtype=np.float32)
    empty = np.array([], dtype=np.float32)
    tiny_1 = np.array([0.5], dtype=np.float32)
    tiny_10 = (0.4 * np.sin(2 * np.pi * 440 * np.arange(10) / sr)).astype(np.float32)
    corrupted = np.array([np.nan, np.inf, -np.inf, 0.0, 0.2], dtype=np.float32)

    quiet_sine = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    loud_sine = (0.7 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    bright_sine = (0.5 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32)
    white_noise = (0.2 * rng.normal(size=sr * 3)).astype(np.float32)

    # Pulsed 120 BPM rhythmic bursts
    pulsed = np.zeros(sr * 3, dtype=np.float32)
    for beat in np.arange(0.0, 3.0, 0.5):
        i0 = int(beat * sr)
        n = min(int(0.07 * sr), len(pulsed) - i0)
        env = np.exp(-np.arange(n) / (0.015 * sr))
        pulsed[i0 : i0 + n] = (
            0.9 * env * (np.sin(2 * np.pi * 120 * np.arange(n) / sr) + 0.3 * rng.normal(size=n))
        ).astype(np.float32)

    expected_keys = {"rms_db", "energy", "crest_factor", "brightness", "flatness", "onset_density"}
    results = {}
    for name, sig in (
        ("silence", silence),
        ("empty", empty),
        ("tiny_1", tiny_1),
        ("tiny_10", tiny_10),
        ("corrupted", corrupted),
        ("quiet_sine", quiet_sine),
        ("loud_sine", loud_sine),
        ("bright_sine", bright_sine),
        ("white_noise", white_noise),
        ("pulsed", pulsed),
    ):
        d = audio.acoustic_descriptors(sig, sr)
        results[name] = d
        assert set(d.keys()) == expected_keys
        for k, v in d.items():
            assert math.isfinite(v), f"{name}.{k} is not finite: {v}"
            if k == "rms_db":
                assert -60.0 <= v <= 0.0
            else:
                assert 0.0 <= v <= 1.0

    # Silence defaults
    assert results["silence"]["rms_db"] == -60.0
    assert results["silence"]["energy"] == 0.0
    assert results["empty"]["energy"] == 0.0

    # Deterministic repeatability
    assert audio.acoustic_descriptors(pulsed, sr) == results["pulsed"]

    # Physical ordering invariants
    assert results["loud_sine"]["rms_db"] > results["quiet_sine"]["rms_db"]
    assert results["loud_sine"]["energy"] > results["quiet_sine"]["energy"]
    assert results["bright_sine"]["brightness"] > results["loud_sine"]["brightness"]
    assert results["white_noise"]["flatness"] > results["loud_sine"]["flatness"] + 0.3
    assert results["pulsed"]["onset_density"] > results["loud_sine"]["onset_density"] + 0.2
    assert results["pulsed"]["crest_factor"] > results["loud_sine"]["crest_factor"] + 0.3


def test_classify_heads_degrades_gracefully_and_runs_mocked_onnx(monkeypatch):
    emb = _rvec(42)

    # No head files on disk -> graceful empty dict
    assert audio.classify_heads(emb) == {}
    assert audio.classify_heads(None) == {}

    # Stage fake cached ONNX head files in tmp models cache
    models_dir = config.cache_dir("models")
    for name in ("danceability", "mood_party", "engagement", "mood_relaxed"):
        (models_dir / audio.ESSENTIA_HEADS[name]["filename"]).write_bytes(b"fake-onnx")

    seen_shapes = []

    class FakeSession:
        def __init__(self, path, opts=None, providers=None):
            self.path = str(path)

        def get_inputs(self):
            return [SimpleNamespace(name="model/Placeholder")]

        def run(self, outputs, feed):
            x = feed["model/Placeholder"]
            seen_shapes.append((x.shape, x.dtype))
            if "danceability" in self.path:
                # ["danceable", "not_danceable"] -> positive_index=0 -> 0.88
                return [np.array([[0.88, 0.12]], dtype=np.float32)]
            if "mood_party" in self.path:
                # ["non_party", "party"] -> positive_index=1 -> 0.77
                return [np.array([[0.23, 0.77]], dtype=np.float32)]
            if "engagement" in self.path:
                # 1-d regression output -> 0.64
                return [np.array([[0.64]], dtype=np.float32)]
            raise RuntimeError("corrupt model")

    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    res = audio.classify_heads(emb)

    assert res == {
        "danceability": pytest.approx(0.88, abs=1e-4),
        "mood_party": pytest.approx(0.77, abs=1e-4),
        "engagement": pytest.approx(0.64, abs=1e-4),
    }
    assert "mood_relaxed" not in res
    assert all(shape == (1, 1280) and dtype == np.float32 for shape, dtype in seen_shapes)

    # Verify audio.analyse includes acoustic + head descriptors and handles emb=None cleanly
    sr = 22050
    sig = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    monkeypatch.setattr(audio, "load", lambda *a, **kw: sig)
    monkeypatch.setattr(audio, "embed", lambda y16: emb)
    analysed = audio.analyse("dummy.mp3", is_preview=True, need_tempo_key=False)
    assert analysed["embedding"] is emb
    assert "energy" in analysed["descriptors"]
    assert analysed["descriptors"]["danceability"] == pytest.approx(0.88, abs=1e-4)

    monkeypatch.setattr(audio, "embed", lambda y16: None)
    analysed_no_emb = audio.analyse("dummy.mp3", is_preview=True, need_tempo_key=False)
    assert analysed_no_emb["embedding"] is None
    assert "energy" in analysed_no_emb["descriptors"]
    assert "danceability" not in analysed_no_emb["descriptors"]


# ---------- contrastive model & descriptors ----------
def test_contrastive_model_separates_overlapping_crates_and_rejections():
    rng = np.random.default_rng(11)

    def rdir():
        return _unit(rng.normal(size=1280))

    genre = rdir()
    d_a = rdir()
    d_b = rdir()
    d_rej = rdir()

    # Two overlapping crates sharing 0.88 of the same genre direction
    c_a = _unit(0.88 * genre + 0.38 * d_a)
    c_b = _unit(0.88 * genre + 0.38 * d_b)
    # Rejected tracks sit very close to Crate A's sound but share an unwanted sub-direction
    c_rej = _unit(0.88 * genre + 0.32 * d_a + 0.36 * d_rej)

    desc_a = {"energy": 0.85, "brightness": 0.70, "onset_density": 0.80}
    desc_b = {"energy": 0.35, "brightness": 0.30, "onset_density": 0.35}
    desc_rej = {"energy": 0.75, "brightness": 0.80, "onset_density": 0.70}

    pos_vecs = [_unit(c_a + 0.18 * rdir()) for _ in range(10)]
    sib_vecs = [_unit(c_b + 0.18 * rdir()) for _ in range(10)]
    rej_vecs = [_unit(c_rej + 0.10 * rdir()) for _ in range(4)]
    bg_vecs = [_unit(0.75 * genre + 0.65 * rdir()) for _ in range(80)]

    pos_f = [scoring.build_feature_vector(v, desc_a, 126.0) for v in pos_vecs]
    sib_f = [scoring.build_feature_vector(v, desc_b, 118.0) for v in sib_vecs]
    rej_f = [scoring.build_feature_vector(v, desc_rej, 126.0) for v in rej_vecs]
    bg_f = [scoring.build_feature_vector(v, None, 122.0) for v in bg_vecs]

    model = scoring.fit_contrastive_model(pos_f, rejected=rej_f, sibling_crate=sib_f, background=bg_f)
    model_no_rej = scoring.fit_contrastive_model(pos_f, sibling_crate=sib_f, background=bg_f)
    assert model is not None and model.mode == "logistic"
    assert model_no_rej is not None

    sample = np.stack(bg_vecs)
    prof_plain = scoring.build_profile(pos_vecs, [126.0] * 10, [], sample, descriptors=[desc_a] * 10)
    prof_contr = scoring.build_profile(
        pos_vecs, [126.0] * 10, [], sample, descriptors=[desc_a] * 10, contrastive_model=model
    )

    test_a = [_unit(c_a + 0.18 * rdir()) for _ in range(12)]
    test_b = [_unit(c_b + 0.18 * rdir()) for _ in range(12)]
    test_r = [_unit(c_rej + 0.10 * rdir()) for _ in range(8)]

    # Contrastive probabilities separate Crate A from Sibling B cleanly
    prob_a = [model.predict_proba(scoring.build_feature_vector(v, desc_a, 126.0)) for v in test_a]
    prob_b = [model.predict_proba(scoring.build_feature_vector(v, desc_b, 118.0)) for v in test_b]
    prob_r = [model.predict_proba(scoring.build_feature_vector(v, desc_rej, 126.0)) for v in test_r]
    prob_r_norej = [model_no_rej.predict_proba(scoring.build_feature_vector(v, desc_rej, 126.0)) for v in test_r]

    assert min(prob_a) > max(prob_b)
    assert np.mean(prob_a) - np.mean(prob_b) > 0.25
    # Explicit rejections push down the rejected sub-vibe
    assert np.mean(prob_r) < np.mean(prob_a) - 0.10
    assert np.mean(prob_r) < np.mean(prob_r_norej)

    # Full score_crate_fit with contrastive model widens separation over cosine closeness alone
    plain_a = [scoring.score_crate_fit(prof_plain, v, 126.0, None, descriptors=desc_a)["score"] for v in test_a]
    plain_b = [scoring.score_crate_fit(prof_plain, v, 118.0, None, descriptors=desc_b)["score"] for v in test_b]
    plain_r = [scoring.score_crate_fit(prof_plain, v, 126.0, None, descriptors=desc_rej)["score"] for v in test_r]
    contr_a = [scoring.score_crate_fit(prof_contr, v, 126.0, None, descriptors=desc_a)["score"] for v in test_a]
    contr_b = [scoring.score_crate_fit(prof_contr, v, 118.0, None, descriptors=desc_b)["score"] for v in test_b]
    contr_r = [scoring.score_crate_fit(prof_contr, v, 126.0, None, descriptors=desc_rej)["score"] for v in test_r]
    assert np.mean(contr_a) - np.mean(contr_r) > 2 * (np.mean(plain_a) - np.mean(plain_r))
    assert np.mean(contr_a) - np.mean(contr_b) > np.mean(plain_a) - np.mean(plain_b)


def test_contrastive_model_cold_start_and_empty_inputs():
    a = scoring.build_feature_vector(_rvec(1), {"energy": 0.9}, 128.0)
    b = scoring.build_feature_vector(_rvec(2), {"energy": 0.1}, 95.0)
    c = scoring.build_feature_vector(_rvec(3), {"energy": 0.2}, 100.0)

    # Missing negatives or positives -> None
    assert scoring.fit_contrastive_model([a, b]) is None
    assert scoring.fit_contrastive_model([], rejected=[b]) is None

    # Cold start (len(pos) < 3, len(neg) >= 1) -> prototype-minus-repulsion scorer
    m = scoring.fit_contrastive_model([a], neg_features=[b, c], neg_weights=["rejected", "background"])
    assert m is not None and m.mode == "prototype"
    pa, pb = m.predict_proba(a), m.predict_proba(b)
    assert 0.0 <= pb < 0.5 < pa <= 1.0

    # Identical pos and neg centroids must stay finite at 0.5
    m_deg = scoring.fit_contrastive_model([a], rejected=[a])
    assert m_deg is not None
    assert m_deg.predict_proba(a) == pytest.approx(0.5)


def test_descriptor_fit_separates_energy_profiles():
    base = _rvec(50)
    vecs = np.stack([_unit(base + 0.2 * _rvec(51 + i)) for i in range(5)])
    sample = np.stack([_rvec(500 + i) for i in range(60)])
    hi_desc = {"energy": 0.90, "crest_factor": 0.30, "brightness": 0.75, "flatness": 0.20, "onset_density": 0.85}
    lo_desc = {"energy": 0.15, "crest_factor": 0.85, "brightness": 0.15, "flatness": 0.05, "onset_density": 0.10}

    prof = scoring.build_profile(vecs, [124.0] * 5, [], sample, descriptors=[hi_desc] * 5)
    cand = _unit(base + 0.2 * _rvec(99))

    match = scoring.score_crate_fit(prof, cand, 124.0, None, descriptors=hi_desc)
    mismatch = scoring.score_crate_fit(prof, cand, 124.0, None, descriptors=lo_desc)

    assert match["descriptor_fit"] == pytest.approx(1.0)
    # Only the 5 acoustic descriptors are active (missing Essentia heads don't dilute mismatch)
    assert mismatch["descriptor_fit"] < 0.50
    assert match["score"] > mismatch["score"]


# ---------- co-listening & holdout evaluation ----------
def test_colisten_score_and_library_fit():
    assert scoring.colisten_score(0) == 0.0
    assert scoring.colisten_score(-3) == 0.0
    assert 0.0 < scoring.colisten_score(1) < scoring.colisten_score(3) < scoring.colisten_score(10) < 1.0
    assert scoring.library_fit(0.8, 0) < scoring.library_fit(0.8, 2) < scoring.library_fit(0.8, 6)
    assert scoring.library_fit(0.2, 1) < scoring.library_fit(0.9, 1)


def test_evaluate_holdout_pure_and_with_colisten_votes():
    rng = np.random.default_rng(77)

    def rdir():
        return _unit(rng.normal(size=1280))

    # 1. Clustered crate: pure profile + contrastive achieves high hit rate
    base = rdir()
    tracks_clustered = {}
    owned_clustered = []
    for i in range(10):
        tid = i + 1
        tracks_clustered[tid] = {"vec": _unit(base + 0.35 * rdir()), "bpm": 124.0, "key": "8A"}
        owned_clustered.append(tid)
    for i in range(120):
        tid = 100 + i
        tracks_clustered[tid] = {"vec": rdir(), "bpm": 120.0, "key": "4B"}

    res_clustered = scoring.evaluate_holdout(owned_clustered, tracks_clustered, top_n=20, rounds=5, seed=7)
    assert "error" not in res_clustered
    assert res_clustered["hit_rate_top20"] == pytest.approx(1.0)
    assert res_clustered["used_contrastive"] is True
    assert res_clustered["used_colisten"] is False

    # 2. Dense library where crate tracks blend into the same genre cloud (mirrors RESEARCH.md):
    #    co-listening votes should dramatically boost recovery of hidden crate tracks!
    genre = rdir()
    tracks_dense = {}
    owned_dense = []
    for i in range(10):
        tid = i + 1
        tracks_dense[tid] = {"vec": _unit(0.85 * genre + 0.50 * rdir()), "bpm": 124.0, "key": "8A"}
        owned_dense.append(tid)
    for i in range(150):
        tid = 100 + i
        tracks_dense[tid] = {"vec": _unit(0.85 * genre + 0.50 * rdir()), "bpm": 124.0, "key": "8A"}

    res_no_co = scoring.evaluate_holdout(owned_dense, tracks_dense, top_n=20, rounds=5, seed=7)

    # Per-seed co-listening votes: crate tracks name each other (leakage-free per round!)
    per_seed_votes = {
        s: {t: 1 for t in owned_dense if t != s}
        for s in owned_dense
    }
    res_with_co = scoring.evaluate_holdout(
        owned_dense, tracks_dense, colisten_votes=per_seed_votes, top_n=20, rounds=5, seed=7
    )

    assert res_with_co["used_colisten"] is True
    assert res_with_co["median_rank"] < res_no_co["median_rank"]
    assert res_with_co["hit_rate_top20"] > res_no_co["hit_rate_top20"]
    assert res_with_co["hit_rate_top20"] == pytest.approx(1.0)

    # Flat co-listening vote dict also works
    flat_votes = {tid: 3 for tid in owned_dense}
    res_flat = scoring.evaluate_holdout(
        owned_dense, tracks_dense, colisten_votes=flat_votes, top_n=20, rounds=5, seed=7
    )
    assert res_flat["used_colisten"] is True
    assert res_flat["hit_rate_top20"] == pytest.approx(1.0)

    # Verify batch scorer matches score_crate_fit identically
    sample = np.stack([tracks_clustered[t]["vec"] for t in range(100, 160)])
    pos_f = [scoring.build_feature_vector(tracks_clustered[t]["vec"], {"energy": 0.8}, 124.0) for t in owned_clustered]
    bg_f = [scoring.build_feature_vector(tracks_clustered[t]["vec"], {"energy": 0.4}, 120.0) for t in range(100, 130)]
    model = scoring.fit_contrastive_model(pos_f, background=bg_f)
    prof = scoring.build_profile(
        [tracks_clustered[t]["vec"] for t in owned_clustered],
        [124.0] * len(owned_clustered),
        ["8A"] * len(owned_clustered),
        sample,
        descriptors=[{"energy": 0.8}] * len(owned_clustered),
        contrastive_model=model,
    )
    probe_ids = [1, 2, 100, 105, 110]
    probe_vecs = np.stack([tracks_clustered[t]["vec"] for t in probe_ids])
    probe_bpms = [124.0, None, 120.0, 90.0, 126.0]
    probe_descs = [{"energy": 0.8}, None, {"energy": 0.3}, {"energy": 0.5}, {"energy": 0.85}]
    batch_scores = scoring._score_crate_batch(prof, probe_vecs, probe_bpms, probe_descs)
    single_scores = [
        scoring.score_crate_fit(prof, probe_vecs[i], probe_bpms[i], None, descriptors=probe_descs[i])["score"]
        for i in range(len(probe_ids))
    ]
    assert np.allclose(batch_scores, single_scores, atol=1e-6)


def test_mixed_tempo_crate_scores_each_of_its_tempos():
    base = _rvec(2)
    bpms = [124.0, 125.0, 125.0, 126.0, 173.0, 174.0, 174.0]
    vecs = np.stack([_unit(base + 0.2 * _rvec(20 + i)) for i in range(len(bpms))])
    prof = scoring.build_profile(vecs, bpms, [])
    cand = _unit(base + 0.2 * _rvec(99))

    def tempo(bpm):
        return scoring.score_crate_fit(prof, cand, bpm, None)["tempo"]

    assert tempo(125.0) > 0.95 and tempo(174.0) > 0.95 and tempo(87.0) > 0.95
    assert tempo(150.0) < 0.01  # between the two tempos fits neither


def test_votes_from_many_seeds_stay_on_the_tuned_scale():
    assert scoring.vote_scale(3) == 1.0 and scoring.vote_scale(8) == 1.0
    assert scoring.vote_scale(32) == 0.25
    per_seed = {s: {99: 1} for s in range(32)}
    assert scoring._round_votes(per_seed, range(32)) == {99: 8.0}
