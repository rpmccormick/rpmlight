"""Standalone On-Panel Atmosphere CastV2 Photo Sender, Delay Curve & Album Parser."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import math
import re
import socket
import ssl
import struct
import threading
import time
import urllib.parse

MIN_PHOTO_DELAY_S = 4.5
MAX_PHOTO_DELAY_S = 20.0
QUIET_AMBIENT_AFTER_S = 55.0
DEFAULT_SLIDER_PCT = 50
DEFAULT_AMBILED_BRIGHTNESS_PCT = 25

_SLIDER_CURVE_POINTS: tuple[tuple[float, float], ...] = (
    (1.0, MAX_PHOTO_DELAY_S),
    (25.0, 16.5),
    (50.0, 13.0),
    (75.0, 8.5),
    (100.0, MIN_PHOTO_DELAY_S),
)

_PEXELS_ID_RE = re.compile(r"/photos/(\d+)/")
_GPHOTOS_ID_RE = re.compile(r"googleusercontent\.com/(?:pw/)?([A-Za-z0-9_-]{16,})")
_SUBJECT_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "at", "by", "for", "from", "in", "into", "near", "of", "on", "or",
        "over", "some", "the", "to", "two", "three", "with", "modern", "vintage", "cute",
        "beautiful", "colorful", "bright", "dark", "warm", "golden", "hour", "view", "photo",
        "close", "up", "little", "big", "large", "small", "huge", "giant", "fresh", "classic",
    }
)
_CONVERSATIONAL_FILLER_WORDS = frozenset(
    {
        "a", "about", "above", "across", "actually", "after", "afternoon", "again", "against",
        "aha", "ahh", "all", "almost", "along", "already", "also", "although", "always", "am",
        "allowed", "among", "an", "and", "another", "any", "anybody", "anyone", "anything", "anyway",
        "anyways", "anywhere", "are", "aren't", "around", "as", "at", "awesome", "back", "bad",
        "basically", "be", "because", "been", "before", "behind", "being", "believe", "believed",
        "below", "between", "beyond", "both", "bro", "but", "by", "bye", "came", "can", "can't",
        "cannot", "cause", "certainly", "check", "closed", "come", "comes", "coming", "cool",
        "correct", "could", "couldn't", "crazy", "dang", "darn", "definitely", "did", "didn't",
        "different", "do", "does", "doesn't", "doing", "don't", "done", "down", "dude", "during",
        "each", "early", "eat", "eating", "either", "else", "enough", "even", "evening", "ever",
        "every", "everybody", "everyone", "everything", "everywhere", "exactly", "excuse", "far",
        "fast", "favorite", "feel", "feeling", "feels", "felt", "few", "find", "finding", "finds",
        "fine", "first", "folks", "for", "forward", "found", "friday", "from", "funny", "gave",
        "get", "gets", "getting", "give", "given", "gives", "giving", "go", "god", "goes",
        "going", "gone", "good", "gosh", "got", "gotta", "gotten", "great", "guess", "guessed",
        "guy", "guys", "had", "hadn't", "happen", "happened", "has", "hasn't", "have", "haven't",
        "having", "he", "he'd", "he'll", "he's", "heck", "hello", "her", "here", "here's", "hers",
        "herself", "hey", "hi", "him", "himself", "his", "hmm", "hold", "hour", "hours", "how",
        "how's", "however", "huh", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "indeed",
        "instead", "into", "is", "isn't", "it", "it'll", "it's", "its", "itself", "just", "keep",
        "keeping", "keeps", "kept", "kind", "kinda", "knew", "know", "knowing", "known", "knows",
        "last", "late", "later", "least", "less", "let", "let's", "lets", "like", "liked",
        "likely", "literally", "little", "lol", "long", "look", "looked", "looking", "looks",
        "lot", "lots", "made", "make", "makes", "making", "man", "many", "may", "maybe", "me",
        "mean", "meaning", "means", "meant", "might", "mine", "minute", "minutes", "monday",
        "month", "months", "more", "morning", "most", "mostly", "much", "must", "my", "myself",
        "nah", "near", "nearly", "need", "needed", "needing", "needs", "neither", "never", "new",
        "next", "nice", "no", "nobody", "none", "nope", "nor", "not", "nothing", "now", "nowhere",
        "of", "off", "often", "oh", "ok", "okay", "old", "on", "once", "one", "ones", "only",
        "onto", "ooh", "open", "or", "other", "others", "ought", "our", "ours", "ourselves",
        "out", "over", "own", "part", "people", "perhaps", "person", "personal", "place", "play",
        "played", "playing", "please", "plus", "point", "pretty", "probably", "put", "puts",
        "putting", "quite", "rather", "ready", "real", "really", "right", "round", "said", "same",
        "saturday", "saw", "say", "saying", "says", "second", "seconds", "see", "seeing", "seem",
        "seemed", "seems", "seen", "sees", "seriously", "several", "shall", "she", "she'd",
        "she'll", "she's", "should", "shouldn't", "since", "so", "some", "somebody", "somehow",
        "someone", "something", "sometimes", "somewhere", "soon", "sorry", "sort", "sorta",
        "start", "started", "still", "stop", "stopped", "stuff", "such", "sunday", "super",
        "sure", "take", "taken", "takes", "taking", "talk", "talked", "talking", "talks", "tell",
        "telling", "tells", "thank", "thanks", "that", "that'll", "that's", "the", "their",
        "theirs", "them", "themselves", "then", "there", "there's", "these", "they", "they'd",
        "they'll", "they're", "they've", "thing", "things", "think", "thinking", "thinks",
        "third", "this", "those", "though", "thought", "three", "through", "thursday", "till",
        "time", "times", "to", "today", "together", "told", "tomorrow", "tonight", "too", "took",
        "totally", "toward", "towards", "tried", "tries", "true", "truly", "try", "trying",
        "tuesday", "turn", "turned", "two", "uh", "um", "under", "unless", "until", "up", "upon",
        "us", "use", "used", "uses", "using", "usually", "very", "wait", "waiting", "walk",
        "walked", "walking", "wanna", "want", "wanted", "wanting", "wants", "was", "wasn't",
        "watch", "watching", "way", "ways", "we", "we'd", "we'll", "we're", "we've", "wednesday",
        "week", "weeks", "weird", "well", "went", "were", "weren't", "what", "what's", "whatever",
        "when", "whenever", "where", "where's", "wherever", "whether", "which", "while", "who",
        "who's", "whoa", "whole", "whom", "whose", "why", "will", "with", "within", "without",
        "won't", "wonder", "word", "words", "work", "worked", "working", "works", "would",
        "wouldn't", "wow", "wrong", "ya", "y'all", "yeah", "year", "years", "yep", "yes",
        "yesterday", "yet", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
        "yourself", "yourselves",
    }
)
_AMBIGUOUS_SINGLE_WORDS = frozenset(
    {
        "launch", "camera", "cameras", "photo", "photos", "picture", "pictures", "image",
        "images", "video", "videos", "screen", "television", "light", "lights", "sound",
        "voice", "music", "house", "living", "phrase", "phrases", "bathroom", "toilet",
        "restroom", "microphone", "dirty", "therapy", "blowing", "catching", "crowded",
    }
)
_BANNED_CURATE_TOPICS = frozenset(
    {
        "bathroom", "restroom", "toilet", "urinal", "pee", "peeing", "poop", "feces", "diaper",
        "dirty", "filthy", "therapy", "therapist", "depression", "pill", "pills",
        "medicine bottle", "youtube video logo", "atlas view map", "glowing studio microphone",
        "studio microphone", "microphone", "computer screen", "television screen",
        "blank screen", "error message", "question mark", "crowded", "correct", "incorrect",
        "phrase", "phrases", "sentence", "word", "words", "catching", "blowing", "working",
        "talking", "looking", "saying", "going", "making", "taking", "getting", "having",
        "thinking", "trying", "waiting", "morning", "afternoon", "evening", "tonight", "today",
        "yesterday", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday", "camera", "cameras", "photo", "photos", "picture", "pictures",
        "image", "images",
    }
)
_BANNED_TOPIC_TOKENS = frozenset(
    {"bathroom", "restroom", "toilet", "urinal", "peeing", "feces", "poop"}
)
_META_COMPLAINT_RE = re.compile(
    r"\b(?:not\s+working|stop\s+this\s+thing|why\s+is\s+it\s+showing|"
    r"stuck\s+on\s+(?:this|that|the)|still\s+on\s+the\s+same)\b",
    re.IGNORECASE,
)
_DISMISS_PHOTO_CUE_RE = re.compile(
    r"\b(?:next\s+(?:photo|picture|image|slide|one)|"
    r"change\s+(?:the\s+)?(?:photo|picture|image|it)|"
    r"different\s+(?:photo|picture|image|one)|"
    r"skip\s+(?:this\s+)?(?:photo|picture|image|one)?|"
    r"another\s+(?:photo|picture|one)|"
    r"(?:wrong|bad|same)\s+(?:photo|picture|image)|"
    r"still\s+(?:quite\s+)?the\s+same|"
    r"get\s+off\s+this\s+(?:photo|picture|one)?)\b",
    re.IGNORECASE,
)
_ROOM_CMD_RE = re.compile(
    r"\b(?:turn\s+(?:on|off|up|down)\s+(?:the\s+)?(?:lights?|lamps?|tv|television|volume|fan|ac|heat|ambiled|ambilight)|"
    r"make\s+(?:it|the\s+room|the\s+lights?|in\s+here)\s+(?:bright(?:er)?|dim(?:mer)?|darker|warmer|cooler)|"
    r"(?:dim|brighten)\s+(?:the\s+)?(?:lights?|room)|"
    r"(?:ok|okay|hey)\s+(?:mcbillstone|billstone|brilliant|google|alexa|siri))\b",
    re.IGNORECASE,
)
_BANNED_SUBSTRINGS = (
    "tanning bed",
    "tanning salon",
    "spray tan",
    "roof shingle",
    "asphalt shingle",
    "light switch",
    "room light",
    "septic",
    "lingerie",
    "underwear",
)
_SHORT_VALID_TOKENS = frozenset({"ox", "rv", "dj", "uk", "la", "dc", "ny", "tv", "ai"})


def extract_photo_id(url: str) -> str:
    """Return a canonical provider-normalized photo identifier so seen images never repeat."""
    clean = url.strip()
    if not clean:
        return ""
    m_px = _PEXELS_ID_RE.search(clean)
    if m_px:
        return f"pexels:{m_px.group(1)}"
    m_gp = _GPHOTOS_ID_RE.search(clean)
    if m_gp:
        return f"gphotos:{m_gp.group(1)}"
    parsed = urllib.parse.urlparse(clean)
    return f"{parsed.netloc.lower()}:{parsed.path}"


def subject_tokens(text: str) -> set[str]:
    """Extract normalized root tokens for subject-shift comparison."""
    out: set[str] = set()
    for raw in re.findall(r"[a-z0-9]{3,}", text.lower()):
        if raw in _SUBJECT_STOP_WORDS or raw.isdigit():
            continue
        stem = raw[:-1] if (len(raw) >= 4 and raw.endswith("s") and not raw.endswith("ss")) else raw
        out.add(stem)
    return out


def is_same_subject(
    prev_root: str,
    prev_topic: str,
    new_root: str,
    new_topic: str,
) -> bool:
    """Return True only when the incoming topic elaborates on the SAME specific subject.

    Prevents distinct subjects sharing a broad tail noun (e.g. 'texas longhorns football' vs
    'notre dame fighting irish football', or 'thanksgiving parade balloons' vs 'hot air balloon')
    from being merged instead of cutting immediately.
    """
    p_toks = subject_tokens(prev_topic or prev_root)
    n_toks = subject_tokens(new_topic or new_root)
    if not p_toks or not n_toks:
        return False
    shared = p_toks & n_toks
    if not shared:
        return False
    smaller = min(len(p_toks), len(n_toks))
    return (len(shared) / smaller) >= 0.66


def is_dismiss_photo_cue(transcript: str) -> bool:
    """Return True when a speaker asks to skip or complains it's the wrong/same photo."""
    return bool(_DISMISS_PHOTO_CUE_RE.search(transcript))


def is_meta_app_complaint(transcript: str) -> bool:
    """Return True for meta remarks about the display/app that should expire stale photos, not curate."""
    return bool(_META_COMPLAINT_RE.search(transcript))


def has_curatable_speech(transcript: str) -> bool:
    """Local pre-filter to avoid wasting Gemini quota on filler fragments ('Got ya', 'Haven't they?')."""
    clean = transcript.strip()
    if len(clean) < 3 or is_meta_app_complaint(clean) or _ROOM_CMD_RE.search(clean):
        return False
    words = [
        w.strip("'")
        for w in re.findall(r"[a-z0-9']+", clean.lower())
        if w.strip("'")
    ]
    if not words:
        return False
    if len(words) == 1:
        w = words[0]
        if (
            len(w) < 5
            or w.isdigit()
            or w in _CONVERSATIONAL_FILLER_WORDS
            or w in _AMBIGUOUS_SINGLE_WORDS
            or w.endswith(("ing", "ed", "ly"))
        ):
            return False
        return True
    for w in words:
        if w in _CONVERSATIONAL_FILLER_WORDS:
            continue
        if w.isdigit() and len(w) == 4:
            return True
        if not w.isdigit() and (len(w) >= 3 or w in _SHORT_VALID_TOKENS):
            return True
    return False


def is_rejected_curate_topic(
    topic: str,
    topic_root: str = "",
    *,
    score: float = 8.0,
    is_answer: bool = False,
    wiki_query: str = "",
) -> bool:
    """Block awkward/meta topics and svsrva.com rate-limit regex-fallback non-nouns."""
    clean = re.sub(r"\s+", " ", topic.strip().lower())
    root = topic_root.strip().lower()
    if not clean:
        return True
    if is_answer:
        return False
    if clean in _BANNED_CURATE_TOPICS or root in _BANNED_TOPIC_TOKENS:
        return True
    if any(sub in clean for sub in _BANNED_SUBSTRINGS):
        return True
    toks = re.findall(r"[a-z0-9]+", clean)
    if not toks or any(t in _BANNED_TOPIC_TOKENS for t in toks):
        return True
    # Single-word low-score (<=7) without wiki_query is svsrva.com's regex fallback signature
    if len(toks) == 1 and not wiki_query.strip() and score <= 7.0:
        w = toks[0]
        if (
            w in _CONVERSATIONAL_FILLER_WORDS
            or w in _AMBIGUOUS_SINGLE_WORDS
            or w.endswith(
                (
                    "ing", "ed", "ly", "tion", "sion", "ment", "ness",
                    "able", "ible", "ous", "ive", "less", "ful",
                )
            )
        ):
            return True
    return False


def choose_photo_plan(
    *,
    score: float,
    available_unseen: int,
    is_answer: bool = False,
    is_ambient: bool = False,
    is_followup: bool = False,
    slider_pct: float = 50.0,
) -> tuple[int, float]:
    """Decide ``(max_angles_to_show, per_photo_dwell_s)`` clamped strictly to ``[4.5, 20.0]``.

    Spoken subjects use up to 4 unseen angles so active conversations crossfade across multiple
    real photos of the spoken topic instead of dropping into unrelated landscape screensavers,
    while any new spoken subject still crossfades immediately once ``MIN_PHOTO_DELAY_S`` elapses.
    """
    if available_unseen <= 0:
        return 0, 12.0
    base_dwell = slider_pct_to_delay_s(slider_pct)
    if is_ambient:
        dwell = max(MIN_PHOTO_DELAY_S, min(MAX_PHOTO_DELAY_S, round(max(base_dwell, 12.0), 1)))
        return 1, dwell
    if is_answer:
        dwell = max(MIN_PHOTO_DELAY_S, min(MAX_PHOTO_DELAY_S, round(base_dwell + 1.0, 1)))
        return min(2, available_unseen), dwell
    if is_followup:
        dwell = max(MIN_PHOTO_DELAY_S, min(MAX_PHOTO_DELAY_S, round(base_dwell, 1)))
        return min(2, available_unseen), dwell
    if score >= 8.0:
        dwell = max(MIN_PHOTO_DELAY_S, min(MAX_PHOTO_DELAY_S, round(base_dwell, 1)))
        return min(4, available_unseen), dwell
    dwell = max(MIN_PHOTO_DELAY_S, min(MAX_PHOTO_DELAY_S, round(base_dwell - 1.5, 1)))
    return min(2, available_unseen), dwell

_ALLOWED_ALBUM_HOSTS = frozenset(
    {"photos.app.goo.gl", "photos.google.com", "www.icloud.com"}
)
_ICLOUD_SHARED_HOST_RE = re.compile(r"^p\d+-sharedstreams\.icloud\.com$", re.IGNORECASE)
_GPHOTOS_TUPLE_RE = re.compile(
    r'\["(https://lh3\.googleusercontent\.com/(?:pw/)?[A-Za-z0-9_-]{20,})",\s*(\d+),\s*(\d+)'
)
_GPHOTOS_URL_RE = re.compile(
    r"(https://lh3\.googleusercontent\.com/pw/[A-Za-z0-9_-]{20,})"
)


def slider_pct_to_delay_s(pct: float) -> float:
    """Map Atmosphere pacing slider (``1..100%``) inside the fluid ``[4.5s, 20.0s]`` window."""
    if not math.isfinite(pct):
        return 13.0
    clamped = max(1.0, min(100.0, float(pct)))
    for idx in range(len(_SLIDER_CURVE_POINTS) - 1):
        p0, d0 = _SLIDER_CURVE_POINTS[idx]
        p1, d1 = _SLIDER_CURVE_POINTS[idx + 1]
        if p0 <= clamped <= p1:
            return round(d0 + ((clamped - p0) / (p1 - p0)) * (d1 - d0), 1)
    return MIN_PHOTO_DELAY_S


def delay_s_to_slider_pct(delay_s: float) -> int:
    """Map photo delay (``5..300s``) back to slider percentage (``1..100%``)."""
    if not math.isfinite(delay_s):
        return DEFAULT_SLIDER_PCT
    clamped = max(MIN_PHOTO_DELAY_S, min(MAX_PHOTO_DELAY_S, float(delay_s)))
    for idx in range(len(_SLIDER_CURVE_POINTS) - 1):
        p0, d0 = _SLIDER_CURVE_POINTS[idx]
        p1, d1 = _SLIDER_CURVE_POINTS[idx + 1]
        if d1 <= clamped <= d0:
            return max(
                1, min(100, round(p0 + ((d0 - clamped) / (d0 - d1)) * (p1 - p0)))
            )
    return DEFAULT_SLIDER_PCT


def is_allowed_personal_album_url(url: str) -> bool:
    """Return ``True`` only for HTTPS Google Photos or iCloud shared album links."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    with contextlib.suppress(ValueError):
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    return host in _ALLOWED_ALBUM_HOSTS or bool(_ICLOUD_SHARED_HOST_RE.match(host))


def parse_google_photos_album_html(html: str, *, max_photos: int = 100) -> list[str]:
    """Extract deduplicated ``=w1920-h1080`` URLs from a Google Photos shared album page."""
    landscape: list[str] = []
    other: list[str] = []
    seen: set[str] = set()
    for match in _GPHOTOS_TUPLE_RE.finditer(html):
        base_url = match.group(1)
        if base_url in seen:
            continue
        seen.add(base_url)
        width, height = int(match.group(2)), int(match.group(3))
        full = f"{base_url}=w1920-h1080"
        if width >= int(height * 0.8):
            landscape.append(full)
        else:
            other.append(full)
        if len(landscape) + len(other) >= max_photos:
            break
    if not seen:
        for match in _GPHOTOS_URL_RE.finditer(html):
            base_url = match.group(1)
            if base_url not in seen:
                seen.add(base_url)
                landscape.append(f"{base_url}=w1920-h1080")
                if len(landscape) >= max_photos:
                    break
    return (landscape + other)[:max_photos]


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    v = value & 0xFFFFFFFFFFFFFFFF
    while v > 0x7F:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v & 0x7F)
    return bytes(out)


def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7
    raise ValueError("truncated varint")


def encode_cast_message(src: str, dst: str, namespace: str, payload: str) -> bytes:
    """Encode a length-prefixed Google Cast v2 protobuf packet."""
    sb, db, nb, pb = src.encode(), dst.encode(), namespace.encode(), payload.encode()
    body = (
        b"\x08\x00"
        + b"\x12"
        + _encode_varint(len(sb))
        + sb
        + b"\x1a"
        + _encode_varint(len(db))
        + db
        + b"\x22"
        + _encode_varint(len(nb))
        + nb
        + b"\x28\x00"
        + b"\x32"
        + _encode_varint(len(pb))
        + pb
    )
    return struct.pack(">I", len(body)) + body


def decode_cast_message_body(body: bytes) -> tuple[str, str, str, str]:
    """Decode ``(source_id, destination_id, namespace, payload_utf8)``."""
    pos = 0
    src = dst = ns = payload = ""
    while pos < len(body):
        tag, pos = _decode_varint(body, pos)
        field_no, wire = tag >> 3, tag & 0x07
        if wire == 0:
            _, pos = _decode_varint(body, pos)
        elif wire == 2:
            ln, pos = _decode_varint(body, pos)
            raw = body[pos : pos + ln]
            pos += ln
            if field_no == 2:
                src = raw.decode("utf-8", errors="replace")
            elif field_no == 3:
                dst = raw.decode("utf-8", errors="replace")
            elif field_no == 4:
                ns = raw.decode("utf-8", errors="replace")
            elif field_no == 6:
                payload = raw.decode("utf-8", errors="replace")
        else:
            break
    return src, dst, ns, payload


class CastV2PhotoSink:
    """Zero-dependency synchronous Google Cast v2 Default Media Receiver client."""

    NS_CONN = "urn:x-cast:com.google.cast.tp.connection"
    NS_HB = "urn:x-cast:com.google.cast.tp.heartbeat"
    NS_RECV = "urn:x-cast:com.google.cast.receiver"
    NS_MEDIA = "urn:x-cast:com.google.cast.media"
    APP_ID = "CC1AD845"

    def __init__(self, host: str, port: int = 8009) -> None:
        self.host = host.strip()
        self.port = port
        self._lock = threading.Lock()
        self._sock: ssl.SSLSocket | None = None
        self._transport_id: str | None = None
        self._session_id: str | None = None
        self._req_id = 1

    def _next_id(self) -> int:
        r = self._req_id
        self._req_id += 1
        return r

    @staticmethod
    def _recv_exact(sock: ssl.SSLSocket, count: int) -> bytes:
        buf = bytearray()
        while len(buf) < count:
            ch = sock.recv(count - len(buf))
            if not ch:
                raise EOFError("Cast TLS connection closed")
            buf.extend(ch)
        return bytes(buf)

    def _close_unlocked(self) -> None:
        sock = self._sock
        self._sock = None
        self._transport_id = None
        self._session_id = None
        if sock is not None:
            with contextlib.suppress(Exception):
                sock.close()

    def _ensure_session_unlocked(self) -> tuple[ssl.SSLSocket, str]:
        if self._sock is not None and self._transport_id is not None:
            return self._sock, self._transport_id
        self._close_unlocked()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        raw = socket.create_connection((self.host, self.port), timeout=4.0)
        raw.settimeout(6.0)
        tls = ctx.wrap_socket(raw, server_hostname=self.host)
        self._sock = tls
        tls.sendall(
            encode_cast_message(
                "sender-0", "receiver-0", self.NS_CONN, '{"type":"CONNECT","origin":{}}'
            )
        )
        tls.sendall(
            encode_cast_message(
                "sender-0",
                "receiver-0",
                self.NS_RECV,
                json.dumps(
                    {
                        "type": "LAUNCH",
                        "appId": self.APP_ID,
                        "requestId": self._next_id(),
                    }
                ),
            )
        )
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            ln = struct.unpack(">I", self._recv_exact(tls, 4))[0]
            _s, _d, ns, pl = decode_cast_message_body(self._recv_exact(tls, ln))
            if ns == self.NS_HB and '"PING"' in pl:
                tls.sendall(
                    encode_cast_message(
                        "sender-0", "receiver-0", self.NS_HB, '{"type":"PONG"}'
                    )
                )
                continue
            if ns == self.NS_RECV and pl:
                data = json.loads(pl)
                if data.get("type") == "RECEIVER_STATUS":
                    for app in data.get("status", {}).get("applications", []):
                        if app.get("appId") == self.APP_ID and app.get("transportId"):
                            self._transport_id = str(app["transportId"])
                            self._session_id = str(app.get("sessionId") or "")
                            break
                    if self._transport_id:
                        break
        if not self._transport_id:
            self._close_unlocked()
            raise TimeoutError("Cast receiver did not return transportId")
        tls.sendall(
            encode_cast_message(
                "sender-0",
                self._transport_id,
                self.NS_CONN,
                '{"type":"CONNECT","origin":{}}',
            )
        )
        return tls, self._transport_id

    def show_photo(self, url: str, title: str, subtitle: str = "Atmosphere") -> bool:
        if not self.host or not url.startswith("https://"):
            return False
        with self._lock:
            for _ in range(2):
                try:
                    tls, tid = self._ensure_session_unlocked()
                    ctype = (
                        "image/png" if url.lower().endswith(".png") else "image/jpeg"
                    )
                    load_msg = {
                        "type": "LOAD",
                        "requestId": self._next_id(),
                        "autoplay": True,
                        "media": {
                            "contentId": url,
                            "contentType": ctype,
                            "streamType": "NONE",
                            "metadata": {
                                "metadataType": 4,
                                "title": title,
                                "subtitle": subtitle,
                            },
                        },
                    }
                    tls.sendall(
                        encode_cast_message(
                            "sender-0", tid, self.NS_MEDIA, json.dumps(load_msg)
                        )
                    )
                    return True
                except Exception:
                    self._close_unlocked()
        return False

    def stop(self) -> None:
        with self._lock:
            if self._sock is not None:
                with contextlib.suppress(Exception):
                    msg: dict[str, object] = {
                        "type": "STOP",
                        "requestId": self._next_id(),
                    }
                    if self._session_id:
                        msg["sessionId"] = self._session_id
                    self._sock.sendall(
                        encode_cast_message(
                            "sender-0", "receiver-0", self.NS_RECV, json.dumps(msg)
                        )
                    )
            self._close_unlocked()
