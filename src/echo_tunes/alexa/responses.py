"""Builders for Alexa response JSON (speech and AudioPlayer directives)."""

from __future__ import annotations

import logging
import math
import re
import unicodedata

from typing import Any

from echo_tunes.music.catalog import Track

Response = dict[str, Any]

log = logging.getLogger(__name__)


def _ssml_escape(text: str) -> str:
    # Used only inside <speak> SSML, so a real &amp; is safe and Alexa
    # speaks it as "&" instead of the English word "and". Control/format
    # characters (incl. NUL and bidi controls from titles or AI text) are
    # invalid in XML/SSML and can make Alexa reject the whole response:
    # turn each into a space so neighbouring words stay separate.
    clean = "".join(
        " " if unicodedata.category(ch).startswith("C") else ch for ch in text
    )
    return clean.replace("&", "&amp;").replace("<", " ").replace(">", " ").replace('"', "").strip()


def _cap_speech(text: str, cap: int) -> str:
    """Teto de fala: SSML gigante pode fazer a Alexa rejeitar a
    resposta inteira. Corta na ultima frase completa (ou espaco)."""
    if len(text) <= cap:
        return text
    cut = text[:cap]
    for sep in (". ", "! ", "? "):
        i = cut.rfind(sep)
        if i > cap // 2:
            return cut[:i + 1]
    i = cut.rfind(" ")
    return (cut[:i] if i > cap // 2 else cut).rstrip() + "…"


def build(
    speech: str | None = None,
    *,
    reprompt: str | None = None,
    directives: list[dict[str, Any]] | None = None,
    end_session: bool | None = True,
) -> Response:
    body: dict[str, Any] = {}
    # Speech that escapes to nothing (blank/control-only) is omitted:
    # an empty <speak></speak> can make Alexa reject the whole response.
    spoken = _ssml_escape(_cap_speech(speech, 2000)) if speech else ""
    if spoken:
        body["outputSpeech"] = {"type": "SSML", "ssml": f"<speak>{spoken}</speak>"}
    reprompted = _ssml_escape(_cap_speech(reprompt, 500)) if reprompt else ""
    if reprompted:
        body["reprompt"] = {
            "outputSpeech": {"type": "SSML", "ssml": f"<speak>{reprompted}</speak>"}
        }
    if directives:
        body["directives"] = directives
    if end_session is not None:
        body["shouldEndSession"] = end_session
    return {"version": "1.0", "response": body}


def empty() -> Response:
    """For AudioPlayer/PlaybackController events, which must not speak."""
    return {"version": "1.0", "response": {}}


def only(*directives: dict[str, Any]) -> Response:
    """Directives with no speech, for playback events and hardware buttons."""
    return {"version": "1.0", "response": {"directives": list(directives)}}


def _clean_text(value: object, cap: int = 500) -> str:
    """Directive metadata text: no control/format chars (invalid in the
    JSON/XML Alexa parses, and a bidi override can spoof the display),
    whitespace collapsed, length capped."""
    if not isinstance(value, str):
        return ""
    clean = "".join(
        " " if unicodedata.category(ch).startswith("C") else ch for ch in value
    )
    return re.sub(r"\s+", " ", clean).strip()[:cap]


def _clean_token(value: object, cap: int | None = 1024) -> str:
    """Stream/expected-previous token: printable, space-free, capped.

    URLs pass cap=None: truncating a long signed stream URL would break
    its signature and the song would never play.
    """
    if not isinstance(value, str):
        return ""
    clean = "".join(
        ch for ch in value if not unicodedata.category(ch).startswith("C")
    )
    clean = re.sub(r"\s+", "", clean)
    return clean if cap is None else clean[:cap]


def play(
    track: Track,
    *,
    url: str,
    token: str,
    behavior: str = "REPLACE_ALL",
    offset_ms: int = 0,
    expected_previous: str | None = None,
) -> dict[str, Any]:
    if behavior not in ("REPLACE_ALL", "ENQUEUE", "REPLACE_ENQUEUED"):
        log.warning("unknown playBehavior %r; using REPLACE_ALL", behavior)
        behavior = "REPLACE_ALL"
    # offset: bool/float nan/inf/str must not crash or produce an absurd
    # directive value Alexa rejects.
    try:
        offset = int(offset_ms) if not isinstance(offset_ms, bool) else 0
    except (TypeError, ValueError, OverflowError):
        offset = 0
    if isinstance(offset_ms, float) and not math.isfinite(offset_ms):
        offset = 0
    offset = min(max(offset, 0), 7 * 86400 * 1000)
    clean_url = _clean_token(url, cap=None)
    stream: dict[str, Any] = {
        "url": clean_url,
        "token": _clean_token(token),
        "offsetInMilliseconds": offset,
    }
    if behavior == "ENQUEUE":
        # Required by Alexa for ENQUEUE (it drops the directive if the
        # playing token doesn't match); send it sanitized, never raw.
        # Without it Alexa silently discards the song, so play it now
        # (REPLACE_ALL) instead of emitting a directive that does nothing.
        previous = _clean_token(expected_previous)
        if previous:
            stream["expectedPreviousToken"] = previous
        else:
            log.warning("ENQUEUE without expectedPreviousToken; using REPLACE_ALL")
            behavior = "REPLACE_ALL"
    # video_id goes into image URLs: only a plausible id may be spliced
    # in, anything else omits the images instead of breaking the URL.
    video_id = track.video_id if isinstance(track.video_id, str) else ""
    valid_id = bool(re.fullmatch(r"[A-Za-z0-9_-]{6,20}", video_id))
    subtitle = re.sub(
        r",?\s*Tocou [\d.,]+\s*(?:bi|mil|mi)?\s*vezes", "", track.artist or ""
    ) if isinstance(track.artist, str) else ""
    metadata: dict[str, Any] = {
        "title": _clean_text(track.title) or "Sem título",
        "subtitle": _clean_text(subtitle),
    }
    if valid_id:
        metadata["backgroundImage"] = {"sources": [{"url": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg", "widthPixels": 480, "heightPixels": 360}]}
    # Local patch: square cover art on Echo Show screens, derived from the
    # stream URL's origin. Without a real /stream/ base the derived URL would
    # be garbage, so omit the art instead of sending a broken link.
    base, sep, _ = clean_url.partition("/stream/")
    if sep and base.startswith(("http://", "https://")) and valid_id:
        metadata["art"] = {"sources": [{"url": f"{base}/cover/{video_id}.jpg?v=2", "widthPixels": 720, "heightPixels": 720}]}
    elif sep:
        log.warning("stream URL without usable cover base/id; omitting cover art")
    else:
        log.warning("stream URL without /stream/ base; omitting cover art")
    return {
        "type": "AudioPlayer.Play",
        "playBehavior": behavior,
        "audioItem": {"stream": stream, "metadata": metadata},
    }


def stop() -> dict[str, Any]:
    return {"type": "AudioPlayer.Stop"}


def clear_all() -> dict[str, Any]:
    """Stop the playing song and empty the Echo's own queue."""
    return {"type": "AudioPlayer.ClearQueue", "clearBehavior": "CLEAR_ALL"}


def clear_enqueued() -> dict[str, Any]:
    return {"type": "AudioPlayer.ClearQueue", "clearBehavior": "CLEAR_ENQUEUED"}
