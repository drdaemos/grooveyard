"""Text normalisation, track identity and musical keys."""
from __future__ import annotations

import re
import unicodedata

_BRACKETS = re.compile(r"\(.*?\)|\[.*?\]")
_INNER_BRACKET = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]")
_FEAT = re.compile(r"\b(feat|ft|featuring)\.?\s.*$")
_FEAT_START = re.compile(r"^(?:feat|ft|featuring)\b\.?", re.I)
_FEAT_TRAIL = re.compile(r"\s+(?:feat|ft|featuring)\b\.?\s+.*$", re.I)
_DASH_SUFFIX = re.compile(r"\s+-\s+.*$")  # "Title - Radio Edit", "Title - 2016 Remaster"
_DASH_SPLIT = re.compile(r"\s+-\s+")
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
_ARTIST_SPLIT = re.compile(r"\s*(?:,|&|;|/|\bfeat\.?|\bft\.?|\bfeaturing\b|\bvs\.?|(?<=\s)x(?=\s)|\band\b)\s*", re.I)

_RE_HYPHEN = re.compile(r"\bre-(edit|work|worked|fix|mix|mixed|rub)\b", re.I)
_ACAPELLA_NORM = re.compile(r"\b(?:a\s+capp?ella|acc?app?ella)\b", re.I)
_VIP_NORM = re.compile(r"\bv\s*\.\s*i\s*\.\s*p\.?(?=\W|$)", re.I)
_INCH_12 = re.compile(r"\b12\s*(?:\"|''|″|in(?:ch)?(?=\b|$))", re.I)
_INCH_7 = re.compile(r"\b7\s*(?:\"|''|″|in(?:ch)?(?=\b|$))", re.I)
_REMASTER_NOISE = re.compile(
    r"\b(?:(?:19|20)\d{2}\s+)?(?:(?:digital|hd|anniversary|mono|stereo)\s+)*"
    r"remaster(?:ed)?(?:\s+(?:19|20)\d{2})?(?:\s+(?:version|mix|edition))?\b",
    re.I,
)
_NOISE_FULL = re.compile(
    r"^(?:"
    r"(?:(?:19|20)\d{2}\s+)?(?:mono|stereo)(?:\s+(?:version|mix|edit))?"
    r"|(?:explicit|clean|dirty|censored|uncensored)(?:\s+(?:version|edit|mix))?"
    r"|(?:original|album|single|main|lp|cd|standard|digital|vocal)(?:\s+(?:version|mix|track))?"
    r"|(?:original|album|main)\s+edit"
    r"|(?:bonus|hidden|extra)\s+track"
    r"|(?:deluxe|super\s+deluxe|special|limited|collectors?|anniversary|expanded|complete)(?:\s+edition)?"
    r"|(?:19|20)\d{2}(?:\s+(?:version|mix|edition))?"
    r"|version|mix|track"
    r")$"
)
_EDGE_NOISE_LEAD = re.compile(r"^(?:explicit|clean|dirty|mono|stereo|original|album|single|(?:19|20)\d{2})\s+")
_EDGE_NOISE_TRAIL = re.compile(r"\s+(?:explicit|clean|dirty|mono|stereo|(?:19|20)\d{2})$")
_GENERIC_VERSION_PHRASE = re.compile(
    r"^(?:"
    r"(?:extended|club|12inch|full\s+length|full)(?:\s+(?:extended|club|12inch|vocal))?(?:\s+(?:mix|version|edit|single))?"
    r"|(?:radio|short|single|video|7inch)(?:\s+(?:edit|mix|version|cut))?|7inch|edit"
    r"|(?:(?:extended|club|vocal|12inch|radio|short)\s+)*dub(?:\s+(?:mix|remix|version|edit|extended|club|vocal))*"
    r"|(?:(?:extended|club|radio|12inch|short)\s+)*(?:vip|bootleg|flip|refix|mashup|remix|rework)(?:\s+(?:mix|remix|edit|version))*"
    r"|(?:extended|radio|club|live|acoustic|vocal)?\s*(?:acapella|instrumental|instr|inst)"
    r"|(?:acoustic|unplugged|live)(?:\s+(?:version|mix|edit|session|recording))?"
    r")$"
)

_DUB_RE = re.compile(
    r"^(?:(?P<who>.+?)\s+)?(?:(?:extended|club|vocal|original|12inch|radio|short)\s+)*"
    r"dub(?:\s+(?:mix|remix|version|edit|rework|extended|club|vocal))*$"
)
_DUB_BY_RE = re.compile(r"^dub(?:\s+mix)?\s+by\s+(?P<who>.+)$")
_SPECIAL_REMIX_RE = re.compile(
    r"^(?:(?P<who>.+?)\s+)?(?:(?:extended|club|radio|original|12inch|short)\s+)*"
    r"(?P<kind>vip|bootleg|flip|refix|mashup)(?:\s+(?:mix|remix|edit|version|rework|extended|club|radio))*$"
)
_SPECIAL_REMIX_BY_RE = re.compile(r"^(?P<kind>vip|bootleg|flip|refix|mashup)(?:\s+(?:mix|remix))?\s+by\s+(?P<who>.+)$")
_REMIX_RE = re.compile(
    r"^(?:(?P<who>.+?)\s+)?(?:(?:extended|club|radio|original|12inch|7inch|short|vocal|classic)\s+)*"
    r"(?:remix|remixed|rework|reworked|reedit|rerub|rub)(?:\s+(?:mix|edit|version|extended|club|radio|12inch|7inch))*$"
)
_REMIX_BY_RE = re.compile(r"^(?:remix|remixed|rework|reworked)(?:\s+version)?\s+by\s+(?P<who>.+)$")
_EXTENDED_RE = re.compile(
    r"^(?:"
    r"extended(?:\s+(?:club|vocal|12inch))?(?:\s+(?:mix|version|edit))?"
    r"|club(?:\s+(?:extended|vocal))?(?:\s+(?:mix|version|edit))"
    r"|vocal\s+(?:extended|club)(?:\s+(?:mix|version|edit))?"
    r"|12inch(?:\s+(?:extended|club|vocal))?(?:\s+(?:mix|version|edit|single))?"
    r"|full(?:\s+length)?(?:\s+(?:mix|version))?"
    r")$"
)
_RADIO_RE = re.compile(
    r"^(?:"
    r"(?:radio|short|single|video)\s+(?:edit|mix|version|cut)"
    r"|7inch(?:\s+(?:single\s+)?(?:edit|mix|version|cut))?"
    r"|edit"
    r")$"
)
_NAMED_EDIT_MIX_RE = re.compile(
    r"^(?P<who>.+?)\s+(?:(?:extended|club|radio|12inch|7inch|short|vocal|classic)\s+)*(?:edit|mix)$"
)
_NON_REMIXER_WORDS = {
    "original", "album", "single", "main", "mono", "stereo", "clean", "explicit",
    "dirty", "vocal", "full", "bonus", "extended", "club", "radio", "short",
    "video", "12inch", "7inch", "standard", "digital", "lp", "cd",
}
_KIND_PRIORITY = {
    "acapella": 1,
    "instrumental": 2,
    "dub": 3,
    "remix": 4,
    "acoustic": 5,
    "live": 6,
    "extended": 7,
    "radio": 8,
    "original": 9,
}


def fold(text: str | None) -> str:
    """Lowercase, strip accents (keeping Cyrillic), collapse non-word characters."""
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _NON_WORD.sub(" ", text).replace("_", " ").strip()


_CYRILLIC = re.compile(r"[\u0400-\u04ff]")
_TO_LATIN = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "ґ": "g", "д": "d", "е": "e", "є": "e", "ж": "zh", "з": "z", "и": "i",
    "і": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ў": "u", "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "", "ы": "i", "ь": "", "э": "e",
    "ю": "iu", "я": "ia",
})
_ONE_SPELLING = [(re.compile(a), b) for a, b in (
    (r"shch|sch", "sh"), (r"kh", "h"), (r"ts|tz", "c"), (r"x", "ks"), (r"w", "v"), (r"[yj]", "i"), (r"(\w)\1+", r"\1"),
)]


def has_cyrillic(text: str | None) -> bool:
    return bool(_CYRILLIC.search(text or ""))


def latin(text: str | None) -> str:
    """Folded text in Latin letters, with the usual ways to write Cyrillic names made equal."""
    text = fold(text).translate(_TO_LATIN)
    for pattern, one in _ONE_SPELLING:
        text = pattern.sub(one, text)
    return text


def search_words(text: str | None) -> str:
    """Lowercase words without Latin accents. Unlike fold, й stays й, because й and и are different letters in a search."""
    text = unicodedata.normalize("NFC", (text or "").lower()).replace("ё", "е")
    text = "".join(c if has_cyrillic(c) else fold(c) or " " for c in text)
    return " ".join(text.split())


def base_title(title: str | None) -> str:
    """Song title without version, remix or featuring info."""
    t = (title or "").lower()
    t = _BRACKETS.sub(" ", t)
    t = _DASH_SUFFIX.sub("", t)
    t = _FEAT.sub("", t)
    return fold(t)


def _extract_qualifiers(title: str | None) -> list[str]:
    """Extract parenthetical, bracketed, and trailing dash qualifiers before stripping."""
    raw = title or ""
    quals: list[str] = []
    rest = raw
    while True:
        matches = list(_INNER_BRACKET.finditer(rest))
        if not matches:
            break
        for m in matches:
            inner = (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
            if inner:
                quals.append(inner)
        rest = _INNER_BRACKET.sub(" ", rest)
    parts = _DASH_SPLIT.split(rest.strip())
    if len(parts) > 1:
        quals.extend(p.strip() for p in parts[1:] if p.strip())
    return quals


def _clean_who(who: str | None) -> str:
    w = fold(who)
    if not w or w in _NON_REMIXER_WORDS or re.fullmatch(r"(?:19|20)\d{2}", w):
        return ""
    return w


def _classify_qualifier(raw_q: str) -> tuple[str, str] | None:
    s = raw_q.strip()
    if not s:
        return None
    if _FEAT_START.match(s):
        dash_parts = _DASH_SPLIT.split(s, maxsplit=1)
        if len(dash_parts) > 1:
            return _classify_qualifier(dash_parts[1])
        return None
    s = _FEAT_TRAIL.sub("", s)
    s = _RE_HYPHEN.sub(r"re\1", s)
    s = _INCH_12.sub(" 12inch ", s)
    s = _INCH_7.sub(" 7inch ", s)
    s = _VIP_NORM.sub(" vip ", s)
    s = _ACAPELLA_NORM.sub(" acapella ", s)
    q = fold(s)
    q = " ".join(_REMASTER_NOISE.sub(" ", q).split())
    if not q or _NOISE_FULL.match(q):
        return None

    # Strip edge noise (e.g. "Clean Radio Edit", "Original Extended Mix") only when the
    # remaining text is a generic version phrase, preserving artist names like "Clean Bandit Remix".
    trimmed = q
    while True:
        nxt = _EDGE_NOISE_LEAD.sub("", trimmed)
        nxt = _EDGE_NOISE_TRAIL.sub("", nxt).strip()
        if nxt == trimmed:
            break
        trimmed = nxt
    if trimmed and trimmed != q and _GENERIC_VERSION_PHRASE.match(trimmed):
        q = trimmed

    if re.search(r"\bacapella\b", q):
        return "acapella", "acapella"
    if re.search(r"\b(?:instrumental|instr|inst)\b", q):
        return "instrumental", "instrumental"

    m = _DUB_BY_RE.match(q) or _DUB_RE.match(q)
    if m:
        who = _clean_who(m.group("who"))
        return "dub", f"dub:{who}" if who else "dub"

    m = _SPECIAL_REMIX_BY_RE.match(q) or _SPECIAL_REMIX_RE.match(q)
    if m:
        kind = m.group("kind")
        who = _clean_who(m.group("who"))
        return "remix", f"{kind}:{who}" if who else kind

    m = _REMIX_BY_RE.match(q) or _REMIX_RE.match(q)
    if m:
        who = _clean_who(m.group("who"))
        return "remix", f"remix:{who}" if who else "remix"

    if _EXTENDED_RE.match(q):
        return "extended", "extended"

    if _RADIO_RE.match(q):
        return "radio", "radio"

    if re.search(r"\b(?:acoustic|unplugged)\b", q):
        return "acoustic", "acoustic"

    if re.search(r"\blive\b", q):
        return "live", "live"

    m = _NAMED_EDIT_MIX_RE.match(q)
    if m:
        who = _clean_who(m.group("who"))
        if who:
            return "remix", f"remix:{who}"

    return None


def parse_version(title: str | None) -> tuple[str, str, str]:
    """Parse a track title into (base_title, mix_kind, version_tag)."""
    bt = base_title(title)
    matches = [res for q in _extract_qualifiers(title) if (res := _classify_qualifier(q)) is not None]
    if not matches:
        return bt, "original", "original"
    best = min(
        enumerate(matches),
        key=lambda item: (_KIND_PRIORITY[item[1][0]], 0 if ":" in item[1][1] else 1, item[0]),
    )[1]
    return bt, best[0], best[1]


def artists_of(artist: str | None) -> list[str]:
    parts = [fold(p) for p in _ARTIST_SPLIT.split(artist or "")]
    return [p for p in parts if p]


def composition_key(artist: str | None, title: str | None) -> str:
    """Version-agnostic song key: primary artist + base title."""
    names = artists_of(artist)
    return f"{names[0] if names else ''}|{base_title(title)}"


def identity(artist: str | None, title: str | None) -> str:
    """Version-agnostic song key: primary artist + base title."""
    return composition_key(artist, title)


def version_key(artist: str | None, title: str | None) -> str:
    """Version-aware track key: primary artist + base title + version tag."""
    bt, _, vtag = parse_version(title)
    names = artists_of(artist)
    return f"{names[0] if names else ''}|{bt}|{vtag}"


def same_song(artist_a: str | None, title_a: str | None, artist_b: str | None, title_b: str | None) -> bool:
    """Same base title and a shared artist. A missing artist never matches: titles alone are too common."""
    bt_a, bt_b = base_title(title_a), base_title(title_b)
    if bt_a != bt_b or not bt_a:
        return False
    a, b = set(artists_of(artist_a)), set(artists_of(artist_b))
    return bool(a & b)


def same_version(artist_a: str | None, title_a: str | None, artist_b: str | None, title_b: str | None) -> bool:
    bt_a, _, vtag_a = parse_version(title_a)
    bt_b, _, vtag_b = parse_version(title_b)
    if bt_a != bt_b or not bt_a or vtag_a != vtag_b:
        return False
    a, b = set(artists_of(artist_a)), set(artists_of(artist_b))
    return bool(a & b)


# ---------- keys ----------
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Camelot number of each major pitch class
_MAJ_TO_CAM = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}


def to_camelot(name: str | None) -> str | None:
    """Normalise 'Dbm', 'F#', '10A', 'A minor', 'Bb Major', 'E MODE_MINOR' to Camelot ('9A')."""
    name = (name or "").strip()
    if not name:
        return None
    m = re.fullmatch(r"0?(\d{1,2})\s*([ABab])", name)
    if m and 1 <= int(m.group(1)) <= 12:
        return f"{int(m.group(1))}{m.group(2).upper()}"
    m = re.match(r"^([A-Ga-g])\s*([#b♯♭]?)\s*(.*)$", name)
    if not m:
        return None
    acc = {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}[m.group(2)]
    pc = (_PC[m.group(1).upper()] + acc) % 12
    rest = m.group(3).lower()
    if "major" in rest or rest.startswith("maj"):
        minor = False
    else:
        minor = "minor" in rest or rest.startswith("m")
    if minor:
        return f"{_MAJ_TO_CAM[(pc + 3) % 12]}A"
    return f"{_MAJ_TO_CAM[pc]}B"


def camelot_distance(a: str | None, b: str | None) -> int | None:
    """0 = same key; 1 = adjacent number or relative major/minor; larger = clashing."""
    if not a or not b:
        return None
    na, la, nb, lb = int(a[:-1]), a[-1], int(b[:-1]), b[-1]
    step = min((na - nb) % 12, (nb - na) % 12)
    return step + (0 if la == lb else 1)


def tempo_ratio(a: float | None, b: float | None) -> float | None:
    """Relative tempo difference, allowing half/double time."""
    if not a or not b:
        return None
    return min(abs(a * f - b) / b for f in (1.0, 0.5, 2.0))
