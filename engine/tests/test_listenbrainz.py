"""ListenBrainz similar tracks: ranking, other releases, caching and outages, with a fake service."""
import pytest
import requests

from grooveyard import db, recommend
from grooveyard.sources import ListenBrainz, Seed

SEED = Seed(1, "Modjo", "Lady (Hear Me Tonight)")
LISTENS = {"michael jackson": 9_000_000, "miike snow": 250_000}


def _row(artist, title, score=0, rid="r"):
    return {"artist_credit_name": artist, "recording_name": title, "score": score, "recording_mbid": rid}


@pytest.fixture
def lb(monkeypatch):
    """A source whose service answers from `replies`: endpoint -> rows, or a function of the query."""
    src = ListenBrainz()
    src.calls, src.replies = [], {"acr-lookup": [_row("Modjo", "Lady (Hear Me Tonight)", rid="lady")]}

    def post(endpoint, query):
        src.calls.append((endpoint, query))
        reply = src.replies.get(endpoint, [])
        return reply(query) if callable(reply) else reply

    monkeypatch.setattr(src, "_post", post)
    monkeypatch.setattr(src, "_artist_listens", lambda: LISTENS)
    return src


def _names(cands):
    return [f"{c.artist} - {c.title}" for c in cands]


def test_very_famous_artists_rank_below_closer_tracks(lb):
    lb.replies["similar-recordings"] = [
        _row("Michael Jackson", "Billie Jean", 100),
        _row("Stardust", "Music Sounds Better With You", 90),
        _row("Modjo", "Lady (Hear Me Tonight)", 95),
        _row("[unknown]", "Mystery", 95),
    ]
    out = lb.for_seed(SEED)
    assert _names(out) == ["Stardust - Music Sounds Better With You", "Michael Jackson - Billie Jean"]
    assert {c.source for c in out} == {"listenbrainz"}


def test_both_data_sets_count_equally_and_merge(lb):
    lb.replies["similar-recordings"] = [_row("A", "One", 1000), _row("B", "Two", 900)]
    lb.replies["mlhd-similar-recordings"] = [_row("C", "Three", 10), _row("B", "Two", 9)]
    assert _names(lb.for_seed(SEED))[0] == "B - Two"
    assert len(lb.for_seed(SEED)) == 3


def test_only_the_best_thirty_are_kept(lb):
    lb.replies["similar-recordings"] = [_row("A", f"Song {i}", 100 - i) for i in range(50)]
    assert _names(lb.for_seed(SEED)) == [f"A - Song {i}" for i in range(30)]


def test_other_releases_are_tried_when_the_first_has_no_data(lb):
    seed = Seed(1, "Benny Benassi", "Satisfaction")
    lb.replies["acr-lookup"] = [_row("Benny Benassi", "Satisfaction", rid="first")]
    lb.replies["recording-search"] = [
        _row("Benny Benassi", "Satisfaction", rid="first"),
        _row("Benny Benassi presents The Biz", "Satisfaction", rid="other"),
        _row("Fat Dog", "Satisfaction", rid="cover"),
    ]
    lb.replies["similar-recordings"] = lambda q: [_row("A", "One", 5)] if q["recording_mbids"] == ["other"] else []
    assert _names(lb.for_seed(seed)) == ["A - One"]


def test_a_wrong_song_from_the_lookup_is_not_used(lb):
    lb.replies["acr-lookup"] = [_row("Someone Else", "Lady", rid="wrong")]
    lb.replies["similar-recordings"] = [_row("A", "One", 5)]
    assert lb.for_seed(SEED) == []


def test_answers_are_cached_also_when_empty(lb):
    lb.for_seed(SEED)
    n = len(lb.calls)
    assert n and lb.for_seed(SEED) == [] and len(lb.calls) == n


def test_order_without_artist_listens_is_not_cached(lb, monkeypatch):
    monkeypatch.setattr(lb, "_artist_listens", dict)
    lb.replies["similar-recordings"] = [_row("A", "One", 5)]
    assert _names(lb.for_seed(SEED)) == ["A - One"]
    assert db.cache_get("listenbrainz:similar:modjo|lady (hear me tonight)", 1e9) is None


def test_artist_listens_fall_back_to_an_old_copy(monkeypatch):
    src = ListenBrainz()

    def down(*a, **k):
        raise requests.ConnectionError

    monkeypatch.setattr(src._http, "get", down)
    assert src._artist_listens() == {}
    db.cache_put("listenbrainz:artists", LISTENS)
    db.connect().execute("UPDATE cache SET fetched_at=0")
    assert src._artist_listens() == LISTENS


def test_one_failed_seed_keeps_the_rest_and_is_asked_again(lb):
    def lookup(q):
        if q["artist_credit_name"] == "Down":
            raise requests.ConnectionError
        return [_row("Modjo", "Lady (Hear Me Tonight)")]

    lb.replies["acr-lookup"] = lookup
    lb.replies["similar-recordings"] = [_row("A", "One", 5)]
    assert _names(lb.for_crate({}, [Seed(2, "Down", "X"), SEED])) == ["A - One"]
    lb.replies["acr-lookup"] = [_row("Down", "X")]
    assert len(lb.for_crate({}, [Seed(2, "Down", "X"), SEED])) == 2


def test_an_outage_is_reported_without_asking_every_seed(lb):
    def down(q):
        raise requests.ConnectionError

    lb.replies["acr-lookup"] = down
    with pytest.raises(requests.ConnectionError):
        lb.for_crate({}, [Seed(i, "A", f"T{i}") for i in range(40)])
    assert len(lb.calls) < 10


def test_a_slow_service_stops_at_the_time_budget(monkeypatch):
    src = ListenBrainz()
    monkeypatch.setattr(src, "_artist_listens", lambda: LISTENS)
    monkeypatch.setattr(src, "budget", -1)
    monkeypatch.setattr(src._http, "post", lambda *a, **k: pytest.fail("asked after the time was up"))
    with pytest.raises(TimeoutError):
        src.for_crate({}, [SEED])


def test_holdout_votes_include_cached_answers(lb):
    seed_id = db.upsert_track({"title": SEED.title, "artist": SEED.artist})
    owned = db.upsert_track({"title": "One", "artist": "A", "file_path": "/a.mp3"})
    lb.replies["similar-recordings"] = [_row("A", "One", 5)]
    lb.for_seed(SEED)
    assert recommend._cached_colisten_votes([seed_id]) == {seed_id: {owned: 1}}
