import pytest

from grooveyard.music import (
    base_title,
    camelot_distance,
    composition_key,
    identity,
    parse_version,
    same_song,
    same_version,
    tempo_ratio,
    to_camelot,
    version_key,
)


@pytest.mark.parametrize(
    "name, camelot",
    [("Dbm", "12A"), ("F#", "2B"), ("10A", "10A"), ("08b", "8B"), ("A minor", "8A"), ("Bb Major", "6B"),
     ("E MODE_MINOR", "9A"), ("E MODE_MAJOR", "12B"), ("C", "8B"), ("", None), ("x", None)],
)
def test_to_camelot(name, camelot):
    assert to_camelot(name) == camelot


def test_camelot_distance():
    assert camelot_distance("8A", "8A") == 0
    assert camelot_distance("8A", "9A") == 1
    assert camelot_distance("12A", "1A") == 1
    assert camelot_distance("8A", "8B") == 1
    assert camelot_distance("8A", "3B") > 1
    assert camelot_distance(None, "8A") is None


def test_titles_and_identity():
    assert base_title("One More Time - Radio Edit") == "one more time"
    assert base_title("Fragments of Time (feat. Todd Edwards)") == "fragments of time"
    assert identity("Daft Punk, Todd Edwards", "Fragments of Time") == identity("Daft Punk", "Fragments Of Time (Feat. Todd Edwards)")
    assert base_title("Кино - Группа крови") == "кино"
    assert same_song("Sister Sledge", "Lost in Music - 1995 Remaster", "Sister Sledge & Dimitri From Paris", "Lost In Music")
    assert not same_song("Sister Sledge", "Lost in Music", "Bee Gees", "Lost in Music")
    assert identity("X Ambassadors", "Renegades") == "x ambassadors|renegades"
    assert identity("Kris Kross Amsterdam x Cheat Codes", "Sex") == "kris kross amsterdam|sex"


def test_tempo_ratio_allows_half_and_double():
    assert tempo_ratio(124, 124) == 0
    assert tempo_ratio(62, 124) == 0
    assert tempo_ratio(120, 124) == pytest.approx(4 / 124)
    assert tempo_ratio(None, 120) is None


@pytest.mark.parametrize(
    "title, expected",
    [
        # Originals & packaging/release noise
        ("One More Time", ("one more time", "original", "original")),
        ("Lost in Music - 1995 Remaster", ("lost in music", "original", "original")),
        ("Lost in Music (2016 Remastered Version)", ("lost in music", "original", "original")),
        ("Lost in Music (Remaster)", ("lost in music", "original", "original")),
        ("Lost in Music (Remastered)", ("lost in music", "original", "original")),
        ("Lost in Music (Mono)", ("lost in music", "original", "original")),
        ("Lost in Music (Stereo)", ("lost in music", "original", "original")),
        ("Lost in Music (Explicit)", ("lost in music", "original", "original")),
        ("Lost in Music (Clean)", ("lost in music", "original", "original")),
        ("Lost in Music (Single Version)", ("lost in music", "original", "original")),
        ("Lost in Music (Album Version)", ("lost in music", "original", "original")),
        ("Lost in Music (Original)", ("lost in music", "original", "original")),
        ("Lost in Music (Original Version)", ("lost in music", "original", "original")),
        ("Lost in Music (Original Mix)", ("lost in music", "original", "original")),
        ("Lost in Music (Bonus Track)", ("lost in music", "original", "original")),
        ("Fragments of Time (feat. Todd Edwards)", ("fragments of time", "original", "original")),
        ("Fragments of Time (ft. Todd Edwards)", ("fragments of time", "original", "original")),
        ("Fragments of Time [Featuring Todd Edwards]", ("fragments of time", "original", "original")),
        # Radio edits
        ("One More Time - Radio Edit", ("one more time", "radio", "radio")),
        ("One More Time (Radio Mix)", ("one more time", "radio", "radio")),
        ("One More Time [Short Edit]", ("one more time", "radio", "radio")),
        ("One More Time (Single Edit)", ("one more time", "radio", "radio")),
        ('One More Time (7" Edit)', ("one more time", "radio", "radio")),
        ("One More Time (Clean Radio Edit)", ("one more time", "radio", "radio")),
        ("One More Time (Radio Edit) [2016 Remaster]", ("one more time", "radio", "radio")),
        # Extended mixes
        ("One More Time (Extended)", ("one more time", "extended", "extended")),
        ("One More Time (Extended Mix)", ("one more time", "extended", "extended")),
        ("One More Time - Extended Version", ("one more time", "extended", "extended")),
        ('Blue Monday (12" Mix)', ("blue monday", "extended", "extended")),
        ("Blue Monday (12 Inch Mix)", ("blue monday", "extended", "extended")),
        ("One More Time (Club Mix)", ("one more time", "extended", "extended")),
        ("One More Time (Full Length)", ("one more time", "extended", "extended")),
        ("One More Time (Original Extended Mix)", ("one more time", "extended", "extended")),
        ("Fragments of Time (feat. Todd Edwards) [Extended Mix]", ("fragments of time", "extended", "extended")),
        # Remixes, reworks, named edits, VIP, bootleg, flip, refix, mashup
        ("Losing It (Fisher Remix)", ("losing it", "remix", "remix:fisher")),
        ("Lost in Music (Dimitri From Paris Club Mix)", ("lost in music", "remix", "remix:dimitri from paris")),
        ("Lost in Music (Soulwax Rework)", ("lost in music", "remix", "remix:soulwax")),
        ("Lost in Music (Purple Disco Machine Edit)", ("lost in music", "remix", "remix:purple disco machine")),
        ("Lost in Music (Mr. Scruff Re-Edit)", ("lost in music", "remix", "remix:mr scruff")),
        ("Losing It (VIP)", ("losing it", "remix", "vip")),
        ("Losing It (V.I.P. Mix)", ("losing it", "remix", "vip")),
        ("Latch (Disclosure VIP)", ("latch", "remix", "vip:disclosure")),
        ("One More Time (Bootleg)", ("one more time", "remix", "bootleg")),
        ("One More Time (DJ Shadow Bootleg)", ("one more time", "remix", "bootleg:dj shadow")),
        ("One More Time (Kaytranada Flip)", ("one more time", "remix", "flip:kaytranada")),
        ("One More Time (Solomun Refix)", ("one more time", "remix", "refix:solomun")),
        ("One More Time (Daft Punk vs Stardust Mashup)", ("one more time", "remix", "mashup:daft punk vs stardust")),
        ("One More Time (Remix by Fisher)", ("one more time", "remix", "remix:fisher")),
        ("One More Time (Tiësto Remix)", ("one more time", "remix", "remix:tiesto")),
        ("One More Time (Fisher Remix) [Extended Mix]", ("one more time", "remix", "remix:fisher")),
        ("One More Time - Fisher Remix - 2019 Remaster", ("one more time", "remix", "remix:fisher")),
        # Artist names containing noise or version words
        ("Rather Be (Clean Bandit Remix)", ("rather be", "remix", "remix:clean bandit")),
        ("Sweet Disposition (Dirty South Club Mix)", ("sweet disposition", "remix", "remix:dirty south")),
        ("Song (Radio Slave Remix)", ("song", "remix", "remix:radio slave")),
        ("Song (Dub Pistols Remix)", ("song", "remix", "remix:dub pistols")),
        # Dubs
        ("Lost in Music (Dub)", ("lost in music", "dub", "dub")),
        ("Lost in Music (Dub Mix)", ("lost in music", "dub", "dub")),
        ("Lost in Music (Vocal Dub)", ("lost in music", "dub", "dub")),
        ("Lost in Music (Kerri Chandler Dub)", ("lost in music", "dub", "dub:kerri chandler")),
        ("Lost in Music (Kerri Chandler Dub Mix)", ("lost in music", "dub", "dub:kerri chandler")),
        ("Lost in Music (Kerri Chandler Vocal Dub)", ("lost in music", "dub", "dub:kerri chandler")),
        ("Lost in Music (Dub by Kerri Chandler)", ("lost in music", "dub", "dub:kerri chandler")),
        # Acoustic, live, instrumental, acapella
        ("Latch (Acoustic)", ("latch", "acoustic", "acoustic")),
        ("Latch (Acoustic Version)", ("latch", "acoustic", "acoustic")),
        ("Latch (MTV Unplugged)", ("latch", "acoustic", "acoustic")),
        ("One More Time (Live)", ("one more time", "live", "live")),
        ("One More Time (Live at Wembley)", ("one more time", "live", "live")),
        ("One More Time (Live from BBC Radio 1)", ("one more time", "live", "live")),
        ("One More Time (Instrumental)", ("one more time", "instrumental", "instrumental")),
        ("One More Time (Instrumental Mix)", ("one more time", "instrumental", "instrumental")),
        ("One More Time (Acapella)", ("one more time", "acapella", "acapella")),
        ("One More Time (A Cappella)", ("one more time", "acapella", "acapella")),
        ("One More Time [Accapella]", ("one more time", "acapella", "acapella")),
        # Cyrillic (fold NFKD strips combining marks, e.g. й -> и, ё -> е)
        ("Кино - Группа крови", ("кино", "original", "original")),
        ("Кино - Группа крови (Live)", ("кино", "live", "live")),
        ("Группа крови (Антоха МС Remix)", ("группа крови", "remix", "remix:антоха мс")),
        ("Группа крови (Диджей Вася Remix)", ("группа крови", "remix", "remix:диджеи вася")),
        ("Группа крови (2020 Remaster)", ("группа крови", "original", "original")),
    ],
)
def test_parse_version(title, expected):
    assert parse_version(title) == expected


def test_keys_and_same_version():
    assert composition_key("Daft Punk", "One More Time (Fisher Remix)") == "daft punk|one more time"
    assert composition_key("Daft Punk", "One More Time") == identity("Daft Punk", "One More Time")
    assert version_key("Daft Punk", "One More Time") == "daft punk|one more time|original"
    assert version_key("Daft Punk", "One More Time - 2016 Remaster") == "daft punk|one more time|original"
    assert version_key("Daft Punk", "One More Time (Fisher Remix)") == "daft punk|one more time|remix:fisher"
    assert version_key("Daft Punk", "One More Time (Extended Mix)") == "daft punk|one more time|extended"

    # Packaging noise matches original
    assert same_version("Sister Sledge", "Lost in Music", "Sister Sledge", "Lost in Music - 1995 Remaster")
    assert same_version("Sister Sledge", "Lost in Music (Explicit)", "Sister Sledge", "Lost in Music (Clean)")
    assert same_version("Sister Sledge", "Lost in Music (Original Mix)", "Sister Sledge", "Lost in Music")

    # Distinct musical versions do NOT match same_version, but DO match same_song
    for variant in (
        "Lost in Music (Dimitri From Paris Remix)",
        "Lost in Music (Dimitri From Paris Club Mix)",
        "Lost in Music (Extended Mix)",
        "Lost in Music - Radio Edit",
        "Lost in Music (Dub Mix)",
        "Lost in Music (Acoustic)",
        "Lost in Music (Live)",
        "Lost in Music (Instrumental)",
        "Lost in Music (Acapella)",
        "Lost in Music (VIP)",
    ):
        assert same_song("Sister Sledge", "Lost in Music", "Sister Sledge", variant)
        assert not same_version("Sister Sledge", "Lost in Music", "Sister Sledge", variant)

    # Matching remixer across different phrasing and collaborating artists
    assert same_version(
        "Sister Sledge", "Lost in Music (Dimitri From Paris Remix)",
        "Dimitri From Paris & Sister Sledge", "Lost in Music (Dimitri From Paris Club Mix)",
    )
    assert not same_version(
        "Sister Sledge", "Lost in Music (Dimitri From Paris Remix)",
        "Sister Sledge", "Lost in Music (Fisher Remix)",
    )
    assert not same_version(
        "Sister Sledge", "Lost in Music (Dimitri From Paris Remix)",
        "Sister Sledge", "Lost in Music (Dimitri From Paris Dub)",
    )
    assert not same_version("Sister Sledge", "Lost in Music", "Bee Gees", "Lost in Music")
    assert not same_version("Artist", "", "Artist", "")
