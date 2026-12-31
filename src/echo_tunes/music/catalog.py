"""Search, radio and (when signed in) your library, from YouTube Music via ytmusicapi; and
search across all of YouTube (``music/youtube.py``) for "play ... on YouTube"."""

from __future__ import annotations

import asyncio
import difflib
import logging
import os
import re
import time
import unicodedata
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

from echo_tunes.cache import BoundedTTLCache
from echo_tunes.music import browse, youtube
from echo_tunes.tokens import is_video_id

log = logging.getLogger(__name__)
T = TypeVar("T")

LIBRARY_LIMIT = 200  # songs taken from a playlist or liked songs
# Alexa gives a skill about 8 seconds to answer, so no YouTube Music call may take longer than
# this (the HTTP session also has its own timeout, see account.TimeoutSession).
CALL_TIMEOUT = 5.0


@dataclass(frozen=True, slots=True)
class Track:
    video_id: str
    title: str
    artist: str
    duration: int | None = None

    @property
    def spoken(self) -> str:
        """What Alexa says: a short title and artist (the player shows the full title)."""
        artist = spoken_artist(self.artist)
        title = spoken_title(self.title, artist)
        return f"{title} by {artist}" if artist else title

    def to_dict(self) -> dict[str, Any]:
        return {"v": self.video_id, "t": self.title, "a": self.artist, "d": self.duration}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Track:
        return cls(video_id=d["v"], title=d["t"], artist=d["a"],
                   duration=_duration(d.get("d")))


@dataclass(frozen=True, slots=True)
class Collection:
    """A named list of songs: a playlist, a mix, or liked songs."""

    title: str
    tracks: list[Track]


class NotSignedIn(Exception):
    """The request needs a YouTube Music account; see ``echo-tunes login``."""


class SignInRejected(NotSignedIn):
    """Signed in, but YouTube Music rejects the account (HTTP 400/401/403): personal features
    fail, while search, radio and browsing carry on without the account (``echo-tunes doctor``
    says why)."""


# How long to keep searching without the account after YouTube Music rejected it, before
# trying the account again (a fixed sign-in, e.g. after enabling an API, is picked up then).
REJECTED_FOR = 600.0
# A retry without the account gets what's left of one call's time, at least RETRY_MIN: the first
# rejected "play ..." still answers within Alexa's ~8 s.
RETRY_GRACE = 1.5
RETRY_MIN = 2.0
_REJECTED = re.compile(r"HTTP (400|401|403)\b|status_code: 40[013]\b")
# ytmusicapi refreshes the token before each signed-in call; when Google refuses, the call fails
# there: 401 unauthorized_client / invalid_client raise these, other 401s a YTMusicServerError
# "OAuth request error. status_code: 401", and 400 invalid_grant (revoked, or expired after
# 7 days in Testing mode) a KeyError('access_token').
_SIGN_IN_ERRORS = frozenset({"BadOAuthClient", "UnauthorizedOAuthClient"})


def _rejected(exc: BaseException) -> bool:
    """The signed-in account was refused (by YouTube Music, or by Google when refreshing its
    token): not a network or server error."""
    name = type(exc).__name__
    if name in _SIGN_IN_ERRORS or (isinstance(exc, KeyError) and exc.args == ("access_token",)):
        return True
    return name == "YTMusicServerError" and bool(_REJECTED.search(str(exc)))


def _why(exc: BaseException) -> str:
    """A short, token-free description of a rejection."""
    if isinstance(exc, KeyError):
        return "Google refused to renew the sign-in (revoked, or expired)"
    text = " ".join(str(exc).split())
    return text.split(", content:")[0][:160]  # never the response body of a token request


class Catalog(Protocol):
    @property
    def signed_in(self) -> bool: ...
    async def search_song(self, query: str) -> Track | None: ...
    async def search_video(self, query: str) -> Track | None: ...
    async def radio(self, video_id: str, limit: int) -> list[Track]: ...
    async def liked_songs(self) -> Collection: ...
    async def playlist(self, name: str) -> Collection | None: ...
    async def mix(self, name: str) -> Collection | None: ...
    async def like(self, video_id: str, cancel: Any = None) -> None: ...
    async def played(self, video_id: str) -> None: ...


# YouTube video titles are written for a screen: "Kesariya - Film Version | Brahmastra | Ranbir
# | Alia | Pritam" or "Rick Astley - Never Gonna Give You Up (Official Music Video) [4K]". Read
# aloud, the parts after the first separator and brackets of pure filler are noise.
_TITLE_SPLIT = re.compile(r"\s+[|‖•]\s+")
# Round and square brackets, also the full-width ones of Japanese and Chinese uploads
# (U+3010/3011 lenticular, U+FF08/FF09, U+FF3B/FF3D).
_OPEN, _CLOSE = "([\u3010\uff08\uff3b", ")]\u3011\uff09\uff3d"
_BRACKETS = re.compile(
    "\\s*[" + re.escape(_OPEN) + "]([^" + re.escape(_CLOSE) + "]*)[" + re.escape(_CLOSE) + "]"
)
_FILLER = frozenset(
    {
        "official", "music", "video", "audio", "lyric", "lyrics", "lyrical", "visualizer",
        "visualiser", "hd", "hq", "4k", "8k", "full", "song", "mv", "remaster", "remastered",
        "version",
    }
)  # fmt: skip
_ARTIST_SUFFIX = re.compile(
    r"(?:\s*-\s*topic|(?-i:(?<=[a-z])VEVO)|\s+official(?:\s+(?:youtube|channel))*)$", re.IGNORECASE
)


def _emoji_part(c: str) -> bool:
    """Pieces that only decorate an emoji: skin tones, the keycap mark, flag tag characters and
    variation selectors (pictographs themselves are category So)."""
    n = ord(c)
    return 0x1F3FB <= n <= 0x1F3FF or 0xE0020 <= n <= 0xE007F or n in (0x20E3, 0xFE0E, 0xFE0F)


def _filler(inside: str) -> bool:
    """True when every word in a bracket is filler: "(Official Music Video)", "[4K]", "(2011
    Remaster)"; not "(Official Remix)" or "(Live from the VMAs)"."""
    words = re.findall(r"\w+", inside.lower())
    return bool(words) and all(w in _FILLER or re.fullmatch(r"\d{4}", w) for w in words)


def _no_emoji(text: str) -> str:
    out = []
    for i, c in enumerate(text):
        if c == "\u200d":  # a joiner only glues emoji together; in Sinhala or Malayalam it's text
            around = text[i - 1 : i] + text[i + 1 : i + 2]
            if any(unicodedata.category(x) == "So" for x in around):
                continue
        if not _emoji_part(c):
            out.append(" " if unicodedata.category(c) == "So" else c)
    return "".join(out)


def _clean(part: str) -> str:
    part = _BRACKETS.sub(lambda m: "" if _filler(m.group(1)) else m.group(0), part)
    # A separator stuck to a word ("|Arijit Singh live") would be read out as "vertical bar".
    return " ".join(_no_emoji(part).split()).strip("|‖• ")


def spoken_title(title: str, artist: str = "") -> str:
    """The part of a title worth saying aloud: the first part with words in it, without filler
    brackets, emoji or a leading "<artist> - "; the full title when nothing is left."""
    parts = [_clean(p) for p in _TITLE_SPLIT.split(title)]
    short = next((p for p in parts if re.search(r"\w", p)), "") or _clean(title) or title
    head, dash, rest = short.partition(" - ")
    if dash and rest and artist and _same(head, artist):
        short = rest
    return short


def spoken_artist(artist: str) -> str:
    """A channel name as people say it: "SonyMusicIndiaVEVO" -> "SonyMusicIndia"."""
    artist = re.sub(r",?\s*Tocou [\d.,]+\s*(?:bi|mil|mi)?\s*vezes", "", artist)
    short = _ARTIST_SUFFIX.sub("", artist.strip()).strip(" ,")
    return short if len(short) >= 4 else artist.strip(" ,")  # "The Official" is a name, not a suffix


def _same(a: str, b: str) -> bool:
    def key(x: str) -> str:
        return re.sub(r"\W", "", x).lower()

    return bool(key(a)) and key(a) == key(b)


def _artists(item: dict[str, Any]) -> str:
    names = [a.get("name", "") for a in item.get("artists") or [] if isinstance(a, dict) and isinstance(a.get("name"), str) and a.get("name")]
    # Play count rides as a fake artist ("Tocou 100 mi vezes") often past
    # the first two names; keep it so popularity scoring can read it.
    # Todos os artistas (o 3o+ pode ser quem ele pediu); o "Tocou X
    # vezes" falso continua no meio pra leitura de plays.
    return ", ".join(dict.fromkeys(names))


def _duration(value: Any) -> int | None:
    """Duracao valida em segundos ou None: aceita int/float finito,
    string numerica e "m:ss"/"h:mm:ss"; bool, negativo, NaN/inf,
    gigante e lixo viram None (nao derrubam nem envenenam a fila)."""
    import math as _math
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if not _math.isfinite(value) or not 0 < value <= 24 * 3600:
            return None
        return int(value) or None
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"\d{1,6}", text):
            secs = int(text)
            return secs if 0 < secs <= 24 * 3600 else None
        m = re.fullmatch(r"(\d{1,3}):([0-5]\d):([0-5]\d)", text)
        if m:
            secs = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            return secs if 0 < secs <= 24 * 3600 else None
        m = re.fullmatch(r"(\d{1,4}):([0-5]\d)", text)
        if m:
            secs = int(m.group(1)) * 60 + int(m.group(2))
            return secs if 0 < secs <= 24 * 3600 else None
    return None


def _track(item: dict[str, Any]) -> Track | None:
    vid = item.get("videoId")
    if not vid or not is_video_id(vid) or item.get("isAvailable") is False:
        return None
    return Track(
        video_id=vid,
        title=(item.get("title") if isinstance(item.get("title"), str) and item.get("title") else "Unknown").strip(),
        artist=_artists(item),
        duration=_duration(item.get("duration_seconds")) or _duration(item.get("lengthSeconds")),
    )


def _item_track(item: browse.Item) -> Track:
    return Track(item.id, item.title, item.subtitle, item.duration)


def _tracks(items: list[dict[str, Any]] | None) -> list[Track]:
    return [t for t in map(_track, items or []) if t]


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def best_match(wanted: str, names: list[str], cutoff: float = 0.55) -> int | None:
    """Index of the name that best matches what was said, tolerating speech-to-text slips."""
    want = normalise(wanted)
    norm = [normalise(n) for n in names]
    if want in norm:
        return norm.index(want)
    # Nome curto so casa por contencao com fronteira de palavra e
    # minimo de 3 letras: "art" nao casa "party", "a" nao casa tudo.
    def _bounded(needle: str, hay: str) -> bool:
        return len(needle) >= 3 and bool(
            re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", hay))
    contains = [i for i, n in enumerate(norm)
                if n and (_bounded(want, n) or _bounded(n, want))]
    if contains:
        return min(contains, key=lambda i: abs(len(norm[i]) - len(want)))
    if len(want) < 3:
        return None
    close = difflib.get_close_matches(want, norm, n=1, cutoff=cutoff)
    return norm.index(close[0]) if close else None


class YTMusicCatalog:
    def __init__(
        self,
        client: Any,
        signed_in: bool,
        *,
        send_history: bool = False,
        youtube: youtube.YouTubeSearch | None = None,
        anonymous: Any = None,
    ) -> None:
        self._yt = client
        # Without the account, for when YouTube Music rejects it (signed in only).
        self._anon = anonymous if signed_in else None
        self._rejected_until = 0.0
        self.rejection: str | None = None  # the last rejection, short (for doctor)
        self._youtube = youtube
        self._signed_in = signed_in
        self._send_history = send_history and signed_in
        # Its own small thread pool: a slow YouTube never starves other work, and calls run
        # side by side instead of queueing behind one another.
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ytmusic")
        # Rebuild da biblioteca em pool proprio: 14 playlists em
        # paralelo nao podem ocupar as threads da busca do pedido
        # (o timeout da busca contava a espera na fila do pool).
        self._lib_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ytmusic-lib")
        self._browser_failed_mtime = None
        self._browser_retry_at = 0.0
        self._browser_failures = 0
        self._searches: BoundedTTLCache[str, Track] = BoundedTTLCache(256, ttl=3600)
        import asyncio as _aio_lock
        self._lib_lock = _aio_lock.Lock()
        self._rejected: dict[str, dict[str, float]] = {}
        self._lib_at = 0.0
        self._lib_keys: set = set()
        self._lib_tracks: dict = {}
        self._lib_task = None
        self._lib_partial_tries = 0
        # Baseline da ultima biblioteca COMPLETA: parcial aceito nao
        # encolhe a referencia em degraus (passada 3).
        self._lib_baseline_keys = 0
        self._lib_baseline_tracks = 0
        self._lib_pl_counts: dict = {}
        self._lib_retry_at = 0.0
        self._last_search: tuple[str, str, float] | None = None
        self._lists: BoundedTTLCache[str, list[dict[str, Any]]] = BoundedTTLCache(4, ttl=600)
        # Browsing results for the player (search, charts, moods, home): small and short-lived.
        self._browsed: BoundedTTLCache[str, Any] = BoundedTTLCache(128, ttl=900)
        # Local patch: reload browser session when the refresh timer rewrites it.
        import os as _os
        from pathlib import Path as _Path
        self._browser_file = _Path(_os.environ.get("ECHO_TUNES_DATA_DIR", "data")) / "google-browser.json"
        try:
            self._browser_mtime = self._browser_file.stat().st_mtime
        except OSError:
            self._browser_mtime = 0.0

    @property
    def signed_in(self) -> bool:
        return self._signed_in

    def reject_last(self, video_id: str) -> None:
        """Quick pause/skip: this track was wrong for that search (learned 2026-12-29)."""
        import time as _t
        if self._last_search and self._last_search[1] == video_id and _t.time() - self._last_search[2] < 180:
            self._rejected.setdefault(self._last_search[0], {})[video_id] = _t.time() + 6 * 3600
            log.info("rejected %s for search %r", video_id, self._last_search[0])
            self._last_search = None

    def _rejected_ids(self, key: str) -> set[str]:
        import time as _t
        now = _t.time()
        for k in list(self._rejected):
            self._rejected[k] = {v: e for v, e in self._rejected[k].items() if e > now}
            if not self._rejected[k]:
                del self._rejected[k]
        return set(self._rejected.get(key, {}))

    async def search_song(self, query: str) -> Track | None:
        key = normalise(query)
        if not key:
            return None
        # Descritor so sai do FIM do pedido: no comeco e identidade
        # ("rap god", "music", "song 2" nao viram "god"/""/"2").
        # O que sai do fim tambem sai da busca externa, da conta de
        # palavra ausente/fama e da query do score/motor (_skey).
        _desc = {"official", "oficial", "phonk", "rap", "musica",
                 "music", "song", "the", "and", "feat", "ft", "audio",
                 "video", "hd", "letra", "lyric", "lyrics"}
        _toks = key.split()
        _end = len(_toks)
        while _end > 1 and _toks[_end - 1] in _desc:
            _end -= 1
        _skey = " ".join(_toks[:_end])
        if not _skey or all(w in _desc or w.isdigit() for w in _toks[:_end]):
            _skey = key  # pedido so de descritor/numero: e o titulo
        # Pedido explicito de letra/official vira preferencia no score.
        _letra_q = bool(re.search(r"\b(letra|lyrics?)\b", key))
        _official_q = bool(re.search(r"\b(official|oficial)\b", key))
        _video_q = bool(re.search(r"\bvideo\b", key))
        _audio_q = bool(re.search(r"\baudio\b", key))
        # Rejeicao aprendida e pelo nucleo (_skey): pausar rapido em
        # "tipo hashirama official" tambem vale pra "tipo hashirama".
        # Cache idem, mas pedido explicito de letra/official nao
        # reaproveita a escolha do pedido simples (nem o contrario).
        # Cache e rejeicao distinguem a INTENCAO: "x", "x letra",
        # "x official video" e "x official audio" sao pedidos
        # diferentes; a escolha/rejeicao de um nao vale pro outro.
        _intent = ("|letra" if _letra_q else "") + \
            ("|official" if _official_q else "") + \
            ("|video" if _video_q else "") + \
            ("|audio" if _audio_q else "")
        _cache_key = _skey + _intent
        _rej_key = _cache_key
        cached = self._searches.get(_cache_key)
        if cached is not None and cached.video_id not in self._rejected_ids(_rej_key):
            import time as _tc
            self._last_search = (_rej_key, cached.video_id, _tc.time())
            return cached
        # Local patch: signed-in search returns obscure homonyms first
        # (measured 2026-12-29: "montagem alucinante" 118 plays vs 66M anon).
        async def _search(f):
            if self._anon is not None:
                _r = list(await self._run(self._anon, CALL_TIMEOUT, "search", _skey, filter=f, limit=20) or [])
                import logging as _lg3
                _lg3.getLogger(__name__).info("raw %s %r n=%d %s", f, key, len(_r),
                    [((x.get("title") if isinstance(x, dict) else None),
                      [(a.get("name") if isinstance(a, dict) else None)
                       for a in (x.get("artists") or [] if isinstance(x, dict) else [])],
                      (x.get("videoId") if isinstance(x, dict) else None),
                      (x.get("isAvailable") if isinstance(x, dict) else None),
                      (x.get("isExplicit") if isinstance(x, dict) else None)) for x in _r[:5]])
                return _r
            return list(await self._call("search", _skey, filter=f, limit=20) or [])
        # Search ranking is unstable between calls (measured 2026-12-29:
        # 100M-play track present in one call, absent in the next). Two song
        # calls merged in parallel make the famous homonym reliably enter.
        import time as _time
        if self._signed_in and self._yt is not None and _time.time() - getattr(self, "_lib_at", 0) > 3600:
            if getattr(self, "_lib_tracks", None):
                # Nao bloqueia o pedido: usa a biblioteca antiga e
                # reconstroi em segundo plano (prazo da Alexa ~8 s).
                if getattr(self, "_lib_task", None) is None or self._lib_task.done():
                    self._lib_task = asyncio.create_task(self._rebuild_library())
            else:
                # Rebuild ja em andamento (background pos-refresh): nao
                # espera o lock; segue direto pra busca externa.
                _lt_task = getattr(self, "_lib_task", None)
                if (_lt_task is None or _lt_task.done()) and not self._lib_lock.locked():
                    # Shielded as a task: if this search hits its
                    # budget and is cancelled, the rebuild keeps
                    # going in background instead of dying and
                    # restarting from zero on every next search.
                    self._lib_task = asyncio.create_task(self._rebuild_library())
                    _lt_task = self._lib_task
                    # Cap the wait: rebuilding 14 playlists can take
                    # ~3 s, the whole search budget. Give it a brief
                    # chance (library hit = instant right answer), then
                    # search externally while it finishes in background
                    # (shielded, so this search cannot cancel it).
                    try:
                        await asyncio.wait_for(asyncio.shield(_lt_task), 0.8)
                    except (TimeoutError, asyncio.TimeoutError):
                        pass
        _lt = getattr(self, "_lib_tracks", {}).get(key)
        if _lt is None and _skey != key and not _intent:
            _lt = getattr(self, "_lib_tracks", {}).get(_skey)
        if _lt is None and len(key) >= 8:
            # A trailing number is a different song ("Tipo Kisame" != "Tipo Kisame 2"),
            # so prefix hits whose remainder is only a number don't count.
            def _same_song(k):
                # Remainder made only of a number / part marker / remix is a
                # different song ("Tipo Kisame Parte 2", "... II", "... Remix").
                toks = k[len(key) + 1:].replace(".", "").split()
                # Resto comecando com numero e outra musica mesmo com
                # sufixo ("2 remaster"); part/chapter/ep idem.
                if toks and toks[0].isdigit():
                    return False
                return not toks or not any(
                    t in ("parte", "part", "chapter", "ep", "pt", "ii", "iii", "iv", "remix", "vol", "volume")
                    for t in toks)
            _hits = [v for k, v in getattr(self, "_lib_tracks", {}).items()
                     if k.startswith(key + " ") and _same_song(k)]
            # Versao live/sped/remix nao pedida nao retorna sem julgar:
            # exclui hits com variante ausente no pedido e escolhe o
            # titulo mais proximo do pedido entre os restantes.
            # Metal/hoodtrap/bregao/official/video nao pedidos idem:
            # prefixo nao pode devolver a versao alternativa salva
            # sem julgar, furando a penalidade de estilo da busca.
            _var = ("live", "sped", "remix", "slowed", "reverb", "nightcore",
                    "acoustic", "instrumental", "extended", "cover", "letra", "lyrics",
                    "tribute", "karaoke", "metal", "hoodtrap", "bregao",
                    "official", "oficial", "video",
                    # Rotulos em portugues, os mais comuns no catalogo BR:
                    # prefixo nao devolve ao vivo/acustica/remasterizado
                    # sem julgar quando nao foi pedido.
                    "ao vivo", "acustico", "acustica", "remasterizado",
                    "remasterizada", "estendido", "estendida",
                    "acelerado", "acelerada", "versao lenta")
            _hits = [h for h in _hits if not any(
                re.search(r"\b" + v + r"\b", normalise(h.title)) and
                not re.search(r"\b" + v + r"\b", key) for v in _var)]
            if _hits and len({normalise(h.artist or "").split(" tocou")[0] for h in _hits}) == 1:
                _lt = min(_hits, key=lambda h: len(normalise(h.title)))
        if _lt is not None and _lt.video_id in self._rejected_ids(_rej_key):
            _lt = None
        if _lt is not None:
            import logging as _lg5
            _lg5.getLogger(__name__).info("search %r -> library %r by %r", key, _lt.title, _lt.artist)
            self._searches.set(_cache_key, _lt)
            import time as _t9
            self._last_search = (_rej_key, _lt.video_id, _t9.time())
            return _lt
        import asyncio as _aio
        _res = await _aio.gather(_search("songs"), _search("songs"),
                                 _search("videos"), return_exceptions=True)
        for _r in _res:
            if isinstance(_r, BaseException):
                log.warning("search source failed: %s", type(_r).__name__)
        if all(isinstance(_r, BaseException) for _r in _res):
            # Every source down is a service error ("tenta de novo"),
            # not an honest "nao encontrei".
            raise RuntimeError("all search sources failed")
        import difflib as _dl
        # Pre-calculo fora do loop de candidatas (performance).
        _qnorm = normalise(query)
        _qt_all = _qnorm.split()
        # Palavras do nucleo (_skey): descritor do fim nao zera a fama
        # nem custa -1.2; descritor no comeco e identidade e fica.
        _qt = list(dict.fromkeys(w for w in _skey.split() if len(w) >= 3))
        _qnums = [w for w in _qt_all if w.isdigit()
                  and not (len(w) == 4 and w[:2] in ("19", "20"))]
        _qnum = _qnums[-1] if len(_qt_all) > 1 and _qnums else None
        _alt_q = bool(re.search(r"\b(metal|hoodtrap|bregao)\b", _qnorm))
        _bad_q = bool(re.search(r"\b(sped up|reverb|nightcore|letra|lyrics?|cover)\b", _qnorm))
        _lib_titles = {k[0] for k in (getattr(self, "_lib_keys", None) or set())}
        def _present(w, toks):
            # Palavra curta (<=4): exata ou similaridade alta
            # (>=0.85, ex. plural "tipo"~"tipos"); o limiar alto nao
            # casa palavra errada ("vida"~"vibe" = 0.5, "tipo"~"tio").
            if len(w) <= 4:
                if w in toks:
                    return True
                return any(x[:1] == w[:1] and abs(len(x) - len(w)) <= 1
                           and _dl.SequenceMatcher(None, w, x).ratio() >= 0.85
                           for x in toks)
            # Fronteira/proporcao, nao substring frouxa ("man" != "manager").
            for x in toks:
                if x == w:
                    return True
                if abs(len(x) - len(w)) <= max(2, len(w) // 3) and \
                        _dl.SequenceMatcher(None, w, x).ratio() >= 0.75:
                    return True
            return False
        def _score(t):
            nt, na = normalise(t.title), normalise(t.artist or "")
            # Rotulo de estilo alternativo nao pedido ("(VERSAO
            # METAL)" no video original do MHRAP) nao e identidade:
            # sem tirar da comparacao, o titulo exato de upload de
            # terceiro vencia o video do artista. A penalidade de
            # estilo continua no _final, diferenciada song/video.
            nt_cmp = nt if _alt_q else " ".join(re.sub(
                r"\b(?:versao\s+)?(?:metal|hoodtrap|bregao)\b", " ", nt).split())
            sc = _dl.SequenceMatcher(None, _skey, nt_cmp).ratio()
            if _skey in nt_cmp or nt_cmp in _skey:
                sc += 0.2
            if nt_cmp.startswith(_skey):
                sc += 0.2
            # Bonus se QUALQUER artista individual esta no pedido
            # (string completa de varios artistas nunca esta).
            for _an in (t.artist or "").split(","):
                _an = normalise(_an).split(" tocou")[0].strip()
                if len(_an) >= 3 and re.search(r"\b" + re.escape(_an) + r"\b", _skey):
                    sc += 0.3
                    break
            if re.search(r"\b(sped up|reverb|nightcore|lyrics?)\b", nt) and not _bad_q:
                sc -= 0.25
            for _w in ("tribute", "cover", "karaoke"):
                # No titulo OU no artista ("Party Tyme Karaoke"
                # com titulo "Sugar (Made Popular By Maroon 5)").
                if re.search(r"\b" + _w + r"\b", nt + " " + na) and not re.search(r"\b" + _w + r"\b", key):
                    sc -= 0.5
            for _w in ("slowed", "extended", "remaster", "live", "acoustic", "instrumental", "remix", "ultra slowed", "ao vivo", "acustico", "acustica", "remasterizado", "remasterizada", "estendido", "estendida", "acelerado", "acelerada", "versao lenta"):
                if _w == "slowed" and ("ultra slowed" in nt or "ultra slowed" in key):
                    continue  # counted once via "ultra slowed"
                _pat = r"\b" + re.escape(_w) + r"\b"
                if re.search(_pat, nt) and not re.search(_pat, key):
                    sc -= 0.3
                if re.search(_pat, key) and not re.search(_pat, nt):
                    sc -= 0.3
            # The user's own library wins homonyms: a saved track beats a famous
            # namesake when he asks by title alone (bench 2026-12-29).
            _lib = getattr(self, "_lib_keys", None) or set()
            if (nt, na.split(" tocou")[0]) in _lib:
                sc += 1.5
            elif nt in _lib_titles:
                sc += 0.6
            return sc
        # Optional external matcher: point ECHO_TUNES_MATCHER_DIR at a
        # directory containing a sync.py with Track + score_candidate()
        # to judge candidates locally. Without it, the local score below
        # is used on its own.
        _app = None
        _proj = os.environ.get("ECHO_TUNES_MATCHER_DIR", "").strip()
        if _proj:
            try:
                import sys as _sys
                if _proj not in _sys.path:
                    _sys.path.insert(0, _proj)
                import sync as _sync
                _app = _sync
            except Exception as _ae:
                import logging as _lg6
                _lg6.getLogger(__name__).warning("matcher unavailable: %s", type(_ae).__name__)
                _app = None
        def _plays_of(t):
            _pm0 = re.search(r"tocou ([\d.,]+)\s*(bi|mil|mi)?\b",
                             (t.artist or "").lower().replace(chr(160), " "))
            if not _pm0:
                return 0.0
            _pn0 = float(_pm0.group(1).replace(".", "").replace(",", "."))
            return _pn0 * {"bi": 1_000_000_000, "mi": 1_000_000,
                           "mil": 1_000}.get(_pm0.group(2) or "", 1)
        _pool_max_plays = [0.0]  # filled once candidates are deduped
        def _final(it):
            i, t, raw = it[0], it[1], it[2]
            base = _score(t)
            _motor = None
            if _app is not None and isinstance(raw, dict):
                try:
                    _motor = _app.score_candidate(_app.Track(title=_skey, artists=[]), raw)
                    base = _motor * 2 + base * 0.5
                except Exception:
                    _motor = None  # motor nao pontuou: sem compensacao depois
            _tt = normalise(t.title or "").split()
            _anorm = normalise(t.artist or "").split(" tocou")[0]
            # Artista tributo/cover/karaoke nao satisfaz palavra do
            # pedido ("Black Sabbath Tribute" nao e o Black Sabbath).
            _at = [] if re.search(r"\b(tribute|cover|karaoke)\b", _anorm) else _anorm.split()
            # Titulo acima da fama: palavra principal no titulo OU no
            # artista ("iron man black sabbath" nao pune a original).
            _key_ok = True
            if _qt:
                _kw = max(_qt, key=len)
                _key_ok = _present(_kw, _tt) or _present(_kw, _at)
            if not _key_ok:
                base -= 0.8
            # Cada palavra do pedido ausente no titulo E no artista
            # custa 1.2 (palavras deduplicadas).
            _missing = 0
            for _w in _qt:
                if not _present(_w, _tt) and not _present(_w, _at):
                    base -= 1.2
                    _missing += 1
            # Numero final e identidade: "tipo kisame 2" != sem numero
            # ou outro numero, e vice-versa.
            # Numero em qualquer posicao relevante ("Song 2 (Remaster)"
            # tem numero 2); ano de remaster nao e identidade.
            _tnums = [w for w in _tt if w.isdigit()
                      and not (len(w) == 4 and w[:2] in ("19", "20"))]
            # Numero do artista conta ("sugar maroon 5", "kryptonite
            # 3 doors down"): a original nao paga por nao ter o
            # numero do nome da banda no titulo.
            _anums = [w for w in _at if w.isdigit()]
            if _qnum is not None and _qnum not in _tnums and _qnum not in _anums:
                base -= 2.5
            elif _qnum is None and _tnums and not all(n in _anums for n in _tnums):
                # Inversa mesmo com palavras extras no pedido (artista
                # etc.): nucleo do titulo sem numero/variante contido
                # no pedido = mesma musica com numero nao pedido.
                _tcore = [w for w in _tt if not w.isdigit() and w not in (
                    "remaster", "remastered", "live", "remix", "version",
                    "versao", "official", "audio", "video", "feat", "ft")]
                if _tcore and all(_present(w, _qt_all) for w in _tcore):
                    base -= 2.5
            # Pedido = titulo + artista exatos ("sugar maroon 5" =
            # Sugar / Maroon 5; "iron man black sabbath" idem): e a
            # faixa certa mesmo quando a song oficial nao vem no
            # pool e so o video oficial compete com upload de letra
            # que tem todas as palavras no titulo. O motor do app
            # recebe artists=[] e nao ve essa identidade.
            _partition = (" ".join(_tt + _at) == _skey
                          or " ".join(_at + _tt) == _skey)
            if not _partition and _tt and _at:
                # "Maroon 5 - Sugar (Official Video)": artista dentro
                # do titulo + descritores nao podem esconder a
                # identidade titulo+artista.
                _core = [w for w in _tt if w not in (
                    "official", "oficial", "video", "audio", "letra",
                    "lyrics", "lyric", "feat", "ft", "hd")]
                if _core[:len(_at)] == _at:
                    _core = _core[len(_at):]
                elif _core[-len(_at):] == _at:
                    _core = _core[:-len(_at)]
                # _core == pedido so conta se o artista tambem esta
                # no pedido; senao upload de terceiro com titulo
                # exato ("tipo Hashirama"/Mundo Animex) ganha a
                # identidade que e do video do artista.
                _partition = bool(_core) and (
                    " ".join(_core + _at) == _skey
                    or " ".join(_at + _core) == _skey
                    or (" ".join(_core) == _skey and _at
                        and all(w in _skey.split() for w in _at)))
            if _partition and _tt and _at:
                # Identidade exata vence upload de letra com plays no
                # pool songs (2,248 x 3,022 medido); com letra pedida,
                # o bonus de letra manda e este fica comum.
                base += 0.8 if _letra_q else 1.8
            # Upload de terceiro (UGC) com titulo exato nao pode
            # vencer o lancamento do canal do artista so pelo
            # titulo: o motor do app pune UGC so -0.04; aqui a
            # preferencia por oficial e mais forte. Candidata UGC
            # unica continua vencendo; letra pedida tem bonus proprio.
            if isinstance(raw, dict) and raw.get("videoType") == "MUSIC_VIDEO_TYPE_UGC":
                base -= 0.25
            _nt = normalise(t.title or "")
            _alt_cand = bool(re.search(r"\b(metal|hoodtrap|bregao)\b", _nt))
            if not _alt_q and _alt_cand:
                # O motor do app ja tetou o score por estilo
                # alternativo (min(score-0.18, 0.71): pelo menos
                # -0.18, dobrado aqui = -0.36). A regra do catalogo
                # substitui essa: video do artista com rotulo errado
                # paga so -0.1; song oficial em outro estilo, -1.0.
                # Sem compensar, o original pagava tres vezes
                # (motor + ratio local + catalogo) e perdia pra
                # upload de terceiro com titulo exato.
                if _motor is not None:
                    # Compensa a perda REAL do motor: pontua de novo
                    # sem o rotulo de estilo no titulo/album. O teto
                    # min(score-0.18, 0.71) perde de 0.18 (score baixo)
                    # ate ~0.29 (score ~1.0); chutar 0.36 fixo (dobro
                    # de 0.18) subcompensava o video original, cujo
                    # score sem rotulo e alto. So compensa se o motor
                    # realmente pontuou esta candidata.
                    try:
                        import copy as _copy
                        _raw2 = _copy.deepcopy(raw)
                        _strip_alt = lambda x: " ".join(re.sub(
                            r"\b(?:versao\s+)?(?:metal|hoodtrap|bregao)\b",
                            " ", x or "", flags=re.IGNORECASE).split())
                        if isinstance(_raw2.get("title"), str):
                            _raw2["title"] = _strip_alt(_raw2["title"])
                        if isinstance(_raw2.get("album"), dict) and \
                                isinstance(_raw2["album"].get("name"), str):
                            _raw2["album"]["name"] = _strip_alt(_raw2["album"]["name"])
                        _motor2 = _app.score_candidate(
                            _app.Track(title=_skey, artists=[]), _raw2)
                        base += max(0.0, min(0.75, 2 * (_motor2 - _motor)))
                    except Exception:
                        pass
                base -= 0.1 if (isinstance(raw, dict) and raw.get("resultType") == "video") else 1.0
            if not _letra_q and re.search(r"\b(letra|lyrics?)\b", _nt):
                base -= 0.5
            # Pediu letra/official explicitamente: prefere quem e isso,
            # nao so deixa de penalizar.
            if _letra_q and re.search(r"\b(letra|lyrics?)\b", _nt):
                # Preferencia FORTE quando e a mesma musica (todas as
                # palavras do pedido no titulo/artista): pedir letra
                # tem que trazer o upload de letra, nao a original
                # famosa. Mas homonimo de outra banda nao ganha o
                # forte so pelo titulo: precisa artista no pedido,
                # estar na biblioteca, ou fama minima frente ao pool
                # ("iron man letra" nao pode trocar Sabbath por
                # homonimo obscuro; "tipo hashirama letra" mantem).
                _artist_in_q = bool(_at) and all(
                    _present(w, _qt_all) for w in _at if len(w) >= 3)
                _in_lib = (normalise(t.title or ""),
                           _anorm) in (getattr(self, "_lib_keys", None) or set())
                _plays_c = _plays_of(t)
                _fame_ok = _pool_max_plays[0] <= 0 or (
                    _plays_c >= 10_000
                    and _plays_c >= 0.001 * _pool_max_plays[0])
                base += 3.0 if (_key_ok and not _missing and
                                (_artist_in_q or _in_lib or _fame_ok)) else 1.2
            if _official_q and re.search(r"\b(official|oficial)\b", _nt):
                base += 0.8
            # "video"/"audio" sem "official" tambem pontua (antes so
            # separava o cache): pedido de video nao volta audio.
            if _video_q and re.search(r"\bvideo\b", _nt):
                base += 0.6
            if _audio_q and re.search(r"\baudio\b", _nt):
                base += 0.6
            if isinstance(raw, dict):
                if _video_q and raw.get("resultType") == "video":
                    base += 0.3
                if _audio_q and raw.get("resultType") == "song":
                    base += 0.3
            import math as _m3
            _pm = re.search(r"tocou ([\d.,]+)\s*(bi|mil|mi)?\b", (t.artist or "").lower().replace(chr(160), " "))
            # Fama so desempata quem tem todas as palavras do pedido
            # (titulo ou artista): "Animals" nao rouba "sugar maroon 5"
            # so por ser do Maroon 5 com 2,4 bi de plays.
            # Fama nao salva estilo alternativo nao pedido: os
            # 45 mil plays da versao metal oficial cancelavam a
            # penalidade dela e ela quase vencia o video original.
            if _pm and _key_ok and not _missing and (_alt_q or not _alt_cand):
                _pn = float(_pm.group(1).replace(".", "").replace(",", "."))
                _pn *= {"bi": 1_000_000_000, "mi": 1_000_000, "mil": 1_000}.get(_pm.group(2) or "", 1)
                base += _m3.log10(_pn + 1) / 4
            return base + max(0.0, 0.1 - i * 0.01)
        _rej = self._rejected_ids(_rej_key)
        _by_id: dict[str, tuple] = {}
        # Indice por fonte; mesmo id: song vence video, depois posicao.
        for _prio, _src in ((0, _res[0]), (0, _res[1]), (1, _res[2])):
            if not isinstance(_src, list):
                continue
            for i, raw in enumerate(_src):
                t = _track(raw) if isinstance(raw, dict) else None
                if t is None or t.video_id in _rej:
                    continue
                _cur = _by_id.get(t.video_id)
                if _cur is None or (_prio, i) < (_cur[3], _cur[0]):
                    _by_id[t.video_id] = (i, t, raw, _prio)
        _pool_max_plays[0] = max((_plays_of(it[1]) for it in _by_id.values()),
                                 default=0.0)
        _scored = sorted(((_final(it), it) for it in _by_id.values()),
                         key=lambda x: x[0], reverse=True)
        _ranked = [it for _sc, it in _scored]
        import logging as _lg2
        _lg2.getLogger(__name__).info("cands %r total=%d %s", key, len(_ranked),
            [(round(_sc, 3), it[1].title, it[1].artist, it[1].video_id) for _sc, it in _scored[:10]])
        track = _ranked[0][1] if _ranked else None
        if track is not None:
            import logging as _lg
            _lg.getLogger(__name__).info("search %r -> %r by %r", key, track.title, track.artist)
        if track is not None:
            self._searches.set(_cache_key, track)
            import time as _t8
            self._last_search = (_rej_key, track.video_id, _t8.time())
        return track

    async def search_video(self, query: str) -> Track | None:
        """The top result of a search on YouTube itself (any video, not only music)."""
        if self._youtube is None:
            return None
        found = await self._youtube.search(query)
        return next((_item_track(i) for i in found), None)

    async def radio(self, video_id: str, limit: int) -> list[Track]:
        data = await self._call("get_watch_playlist", videoId=video_id, radio=True, limit=limit)
        return _tracks((data or {}).get("tracks"))

    # --- your library (signed in) -----------------------------------------------------------
    async def liked_songs(self) -> Collection:
        self._need_account()
        data = await self._mine("get_liked_songs", limit=LIBRARY_LIMIT)
        return Collection("your liked songs", _tracks((data or {}).get("tracks")))

    async def playlist(self, name: str) -> Collection | None:
        self._need_account()
        playlists = await self._cached_list("playlists", "get_library_playlists", limit=None)
        titles = [p.get("title", "") for p in playlists]
        i = best_match(name, titles)
        if i is None:
            return None
        data = await self._mine("get_playlist", playlists[i]["playlistId"], limit=LIBRARY_LIMIT)
        return Collection(titles[i], _tracks((data or {}).get("tracks")))

    async def mix(self, name: str) -> Collection | None:
        """One of your personal mixes from the home page, e.g. "My Supermix", "Discover Mix"."""
        self._need_account()
        home = await self._cached_list("home", "get_home", limit=6)
        mixes = [
            item
            for section in home
            for item in section.get("contents") or []
            if item and item.get("playlistId") and "mix" in (item.get("title") or "").lower()
        ]
        if not mixes:
            return None
        wanted = name if "mix" in name.lower() else f"{name} mix"
        titles = [m["title"] for m in mixes]
        i = best_match(wanted, titles, cutoff=0.6)
        if i is None:
            if normalise(name) not in ("mix", "my mix", "supermix", "my supermix"):
                return None  # asked for a specific mix that isn't there: say so
            i = next((k for k, t in enumerate(titles) if "supermix" in t.lower()), 0)
        chosen = mixes[i]
        data = await self._mine("get_watch_playlist", playlistId=chosen["playlistId"], limit=50)
        return Collection(chosen["title"], _tracks((data or {}).get("tracks")))

    async def like(self, video_id: str, cancel: Any = None) -> None:
        """Like, cooperatively cancellable BEFORE it starts.

        If the caller times out and sets ``cancel`` while this is still
        queued in the pool, the thread checks the event first and the
        like never happens. If it is already executing, the network
        call cannot be undone -- the caller must say so honestly.
        """
        self._need_account()
        from ytmusicapi import LikeStatus
        self._refresh_browser_client()
        if cancel is not None and cancel.is_set():
            raise TimeoutError
        def _do_like():
            if cancel is not None and cancel.is_set():
                raise TimeoutError
            return self._yt.rate_song(video_id, LikeStatus.LIKE)
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout(CALL_TIMEOUT):
                await loop.run_in_executor(self._pool, _do_like)
        except Exception as exc:
            if not (self._signed_in and _rejected(exc)):
                raise
            self._reject(exc)
            raise SignInRejected(self.rejection) from exc

    async def played(self, video_id: str) -> None:
        """Add a song to your YouTube history, so recommendations learn (opt-in)."""
        if not self._send_history:
            return
        try:
            song = await self._mine("get_song", video_id)
            await self._mine("add_history_item", song)
        except Exception as exc:
            log.info("couldn't add %s to history: %s", video_id, exc)

    # --- browsing, for the dashboard's player -------------------------------------------------
    async def search_items(self, query: str, kind: browse.SearchKind) -> list[browse.Item]:
        if kind == "video":
            return await self._youtube.search(query) if self._youtube else []
        key = f"search:{kind}:{normalise(query)}"
        return await self._browse(
            key,
            lambda: self._call(
                "search", query, filter=browse.SEARCH_FILTERS[kind], limit=browse.MAX_ITEMS
            ),
            browse.parse_all,
        )

    async def home(self) -> list[dict[str, Any]]:
        """Home-page rows: quick picks, mixes and playlists (personal when signed in)."""
        return await self._browse("home", lambda: self._call("get_home", limit=6), browse.sections)

    async def charts(self, country: str) -> dict[str, Any]:
        """Trending: chart playlists for the country, and its top artists."""

        def shape(c: Any) -> dict[str, Any]:
            c = c or {}
            lists = [*(c.get("videos") or []), *(c.get("languages") or [])]
            return {
                "playlists": browse.parse_all(lists, 20),
                "artists": browse.parse_all(c.get("artists"), 20),
            }

        code = country.upper() if re.fullmatch(r"[A-Za-z]{2}", country or "") else "ZZ"
        return await self._browse(f"charts:{code}", lambda: self._call("get_charts", code), shape)

    async def moods(self) -> list[dict[str, Any]]:
        """Moods & genres: sections of named categories, each opened with its params."""

        def shape(m: Any) -> list[dict[str, Any]]:
            out = []
            for title, cats in (m or {}).items():
                chips = [
                    {"title": str(c.get("title", ""))[:60], "params": c["params"]}
                    for c in cats or []
                    if isinstance(c, dict) and browse.is_mood_params(str(c.get("params", "")))
                ][:60]
                if chips:
                    out.append({"title": str(title)[:60], "categories": chips})
            return out

        return await self._browse("moods", lambda: self._call("get_mood_categories"), shape)

    async def mood_playlists(self, params: str) -> list[browse.Item]:
        if not browse.is_mood_params(params):
            return []
        return await self._browse(
            f"mood:{params}", lambda: self._call("get_mood_playlists", params), browse.parse_all
        )

    async def library_playlists(self) -> list[browse.Item]:
        self._need_account()
        liked = browse.Item("playlist", "LM", "Liked songs", "Your likes")
        lists = await self._cached_list("playlists", "get_library_playlists", limit=None)
        return [liked, *(i for i in browse.parse_all(lists) if i.id != "LM")]

    async def items_of(self, kind: browse.Kind, item_id: str) -> tuple[str, list[Track]]:
        """The songs behind an item: a playlist, album, artist's top songs, or a song's radio."""
        if kind == "song":
            if not is_video_id(item_id):
                raise ValueError("bad video ID")
            return "Radio", await self.radio(item_id, 25)
        if not browse.is_list_id(item_id):
            raise ValueError("bad ID")
        if kind == "playlist":
            if item_id == "LM":
                liked = await self.liked_songs()
                return "Liked songs", liked.tracks
            if item_id.startswith("RD"):  # mixes and radios
                data = await self._call("get_watch_playlist", playlistId=item_id, limit=50)
                return "Mix", _tracks((data or {}).get("tracks"))
            try:
                data = await self._call("get_playlist", item_id, limit=LIBRARY_LIMIT)
            except Exception as exc:
                if self._signed_in and self._rejecting():  # likely your own, private playlist
                    raise SignInRejected(self.rejection) from exc
                raise
            return str((data or {}).get("title") or "Playlist"), _tracks((data or {}).get("tracks"))
        if kind == "album":
            data = await self._call("get_album", item_id)
            artist = _artists(data or {})
            tracks = [
                t if t.artist else Track(t.video_id, t.title, artist, t.duration)
                for t in _tracks((data or {}).get("tracks"))
            ]
            return str((data or {}).get("title") or "Album"), tracks
        data = await self._call("get_artist", item_id)
        songs = ((data or {}).get("songs") or {}).get("results")
        return str((data or {}).get("name") or "Artist"), _tracks(songs)

    async def _browse(
        self, key: str, fetch: Callable[[], Awaitable[Any]], shape: Callable[[Any], T]
    ) -> T:
        cached = self._browsed.get(key)
        if cached is None:
            cached = shape(await fetch())
            # Answers made without a rejected account aren't kept: the personal ones come back
            # as soon as the account works again.
            if not self._rejecting():
                self._browsed.set(key, cached)
        return cast(T, cached)

    # --- helpers --------------------------------------------------------------------------------
    async def _rebuild_library(self) -> None:
        """Rebuild the library index. A partial build never replaces a
        complete one already in memory; it just retries in ~5 min.
        After 3 partial tries it may be accepted (>=80% of the last
        COMPLETE baseline, keys and tracks), spaced 30 min, without
        shrinking that baseline."""
        import time as _time
        async with self._lib_lock:
            _now = _time.time()
            if getattr(self, "_lib_tracks", None) and _now < getattr(self, "_lib_retry_at", 0.0):
                # Parcial recente: nao rebuilda a cada refresh (~10 min).
                self._lib_at = self._lib_retry_at - 3600
                return
            if _now - getattr(self, "_lib_at", 0) <= 3600 and getattr(self, "_lib_tracks", None):
                return
            try:
                _pls = await self._cached_list("playlists", "get_library_playlists",
                                               limit=None, _pool=self._lib_pool)
                _pl_ids = [_pl.get("playlistId") for _pl in (_pls or []) if _pl.get("playlistId")]
                # Em lotes do tamanho do pool: submeter as 14 de uma
                # vez fazia o timeout de 5 s contar a espera na fila
                # (chamada nem comecava e ja estourava). Lote a lote,
                # o timeout vale desde o inicio da execucao.
                _ds = []
                for _i in range(0, len(_pl_ids), 4):
                    _ds.extend(await asyncio.gather(
                        *[self._mine("get_playlist", _pid, limit=LIBRARY_LIMIT,
                                     _pool=self._lib_pool)
                          for _pid in _pl_ids[_i:_i + 4]],
                        return_exceptions=True))
                _prev_counts = getattr(self, "_lib_pl_counts", None) or {}
                _keys = set(); _ltracks = {}; _counts = {}; _failed = 0
                _failed_empty = 0  # vazia que tinha faixas (vs erro)
                _empty_pids = []
                for _pid, _d in zip(_pl_ids, _ds):
                    if isinstance(_d, BaseException):
                        _failed += 1
                        # -1 = nunca vista completa; preserva p/ vazia
                        # continuar contando falha depois.
                        _counts[_pid] = _prev_counts.get(_pid, -1)
                        continue
                    _tracks_pl = _tracks((_d or {}).get("tracks") if isinstance(_d, dict) else None)
                    if not _tracks_pl and _prev_counts.get(_pid, 0) != 0:
                        # Playlist que tinha faixas e voltou vazia/None
                        # e falha, nao esvaziamento confirmado.
                        _failed += 1
                        _failed_empty += 1
                        _empty_pids.append(_pid)
                        _counts[_pid] = _prev_counts[_pid]
                        continue
                    _counts[_pid] = len(_tracks_pl)
                    for _t in _tracks_pl:
                        _keys.add((normalise(_t.title), normalise(_t.artist or "").split(" tocou")[0]))
                        _ltracks.setdefault(normalise(_t.title), _t)
                _total = len(_ds)
                if _failed and getattr(self, "_lib_tracks", None):
                    # Playlist permanentemente quebrada nao congela a
                    # biblioteca pra sempre: apos 3 tentativas parciais
                    # seguidas, aceita o parcial se >=80% vieram.
                    self._lib_partial_tries = getattr(self, "_lib_partial_tries", 0) + 1
                    # 80% por keys E por _ltracks, contra a baseline da
                    # ultima COMPLETA (parcial aceito nao encolhe a
                    # referencia em degraus).
                    _base_keys = max(getattr(self, "_lib_baseline_keys", 0),
                                     len(getattr(self, "_lib_keys", None) or set()))
                    _base_tracks = max(getattr(self, "_lib_baseline_tracks", 0),
                                       len(getattr(self, "_lib_tracks", None) or {}))
                    _size_ok = (not _base_keys or len(_keys) >= 0.8 * _base_keys) and \
                        (not _base_tracks or len(_ltracks) >= 0.8 * _base_tracks)
                    # Esvaziada pelo usuario: se TODAS as falhas sao
                    # playlists vazias (nenhum erro) por 3 tentativas,
                    # aceita mesmo abaixo de 80% -- senao biblioteca
                    # pequena congela na versao velha pra sempre.
                    _emptied_ok = (self._lib_partial_tries >= 3
                                   and _failed_empty == _failed)
                    if not (self._lib_partial_tries >= 3 and _total
                            and ((_total - _failed) / _total >= 0.8
                                 and _size_ok or _emptied_ok)):
                        log.info("library partial (%d failed, try %d); keeping previous",
                                 _failed, self._lib_partial_tries)
                        self._lib_at = _time.time() - 3300
                        self._lib_retry_at = _time.time() + 300
                        return
                    log.info("library partial accepted after %d tries (%d/%d playlists)",
                             self._lib_partial_tries, _total - _failed, _total)
                    # Zera ao aceitar: o proximo parcial precisa das
                    # 3 tentativas de novo, nao entra direto. Baseline
                    # completa fica; proximo rebuild so em 30 min.
                    self._lib_partial_tries = 0
                    if _emptied_ok:
                        # Esvaziamento confirmado: contagem zera, senao
                        # toda reconstrucao seguinte conta falha de novo.
                        for _pid in _empty_pids:
                            _counts[_pid] = 0
                    self._lib_keys, self._lib_tracks = _keys, _ltracks
                    self._lib_pl_counts = _counts
                    self._lib_at = _time.time() - 1800
                    self._lib_retry_at = _time.time() + 1800
                    log.info("library keys %d failed_playlists %d", len(_keys), _failed)
                    return
                if not _failed:
                    self._lib_partial_tries = 0
                    # So build completo vira baseline nova.
                    self._lib_baseline_keys = len(_keys)
                    self._lib_baseline_tracks = len(_ltracks)
                    self._lib_retry_at = 0.0
                    self._lib_at = _time.time()
                else:
                    # Parcial sem anterior: usa, mas baseline nao nasce
                    # dele e o proximo rebuild espera 30 min.
                    self._lib_at = _time.time() - 1800
                    self._lib_retry_at = _time.time() + 1800
                self._lib_keys, self._lib_tracks = _keys, _ltracks
                self._lib_pl_counts = _counts
                log.info("library keys %d failed_playlists %d", len(_keys), _failed)
            except asyncio.CancelledError:
                # Cancelled rebuild must not loop: next try in ~60 s,
                # searches meanwhile go external (no library yet).
                self._lib_at = _time.time() - 3540
                self._lib_retry_at = _time.time() + 60
                raise
            except Exception as _e:
                log.warning("library build failed: %s", type(_e).__name__)
                self._lib_at = _time.time() - 3540
                self._lib_retry_at = _time.time() + 60

    def _refresh_browser_client(self) -> None:
        try:
            mtime = self._browser_file.stat().st_mtime
        except OSError:
            return
        if mtime == self._browser_mtime:
            return
        # Falha de reload nao pode repetir a cada chamada (tentativa
        # cara + log.exception em todo pedido): backoff crescente
        # pro mesmo arquivo; arquivo novo (mtime diferente) tenta ja.
        if (mtime == getattr(self, "_browser_failed_mtime", None)
                and time.monotonic() < getattr(self, "_browser_retry_at", 0.0)):
            return
        try:
            from ytmusicapi import YTMusic
            from .account import timeout_session
            self._yt = YTMusic(str(self._browser_file), language="pt", location="BR",
                               requests_session=timeout_session())
            self._signed_in = True
            self._rejected_until = 0.0
            self.rejection = None
            self._lists = BoundedTTLCache(4, ttl=600)
            self._searches = BoundedTTLCache(256, ttl=3600)
            self._browsed = BoundedTTLCache(128, ttl=900)
            # Mantem a biblioteca anterior valendo durante o refresh:
            # so marca vencida; o rebuild em background substitui ao
            # completar (parcial nao substitui, ver _rebuild_library).
            self._lib_at = 0
            # Rejeicoes por pausa rapida sobrevivem ao refresh de
            # sessao (senao a faixa errada volta a cada ~10 min), e
            # _last_search tambem: se o refresh cair durante a faixa
            # errada, a pausa rapida ainda precisa aprender.
            # _lib_partial_tries NAO zera no refresh (senao as 3
            # tentativas nunca completam com refresh a cada ~10 min);
            # so sucesso completo ou aceitacao do parcial zera.
            if self._anon is None:
                from .account import anonymous_client
                self._anon = anonymous_client("pt", "BR")
            # Reconstroi a biblioteca em segundo plano, sem bloquear o
            # pedido que disparou o refresh.
            try:
                _loop = asyncio.get_running_loop()
            except RuntimeError:
                _loop = None
            if _loop is not None and (getattr(self, "_lib_task", None) is None or self._lib_task.done()):
                self._lib_task = _loop.create_task(self._rebuild_library())
            self._browser_mtime = mtime
            self._browser_failed_mtime = None
            self._browser_failures = 0
            self._browser_retry_at = 0.0
            log.info("reloaded refreshed YouTube Music browser session")
        except Exception as _exc:
            self._browser_failed_mtime = mtime
            self._browser_failures = getattr(self, "_browser_failures", 0) + 1
            _backoff = min(60.0 * (2 ** (self._browser_failures - 1)), 900.0)
            self._browser_retry_at = time.monotonic() + _backoff
            # Um aviso curto por tentativa espaçada, sem traceback
            # repetido a cada pedido.
            log.warning("failed to reload browser session (%s); retry in %ds",
                        type(_exc).__name__, int(_backoff))

    def _need_account(self) -> None:
        if not self._signed_in:
            raise NotSignedIn

    async def _cached_list(self, key: str, method: str, _pool: Any = None,
                           **kwargs: Any) -> list[dict[str, Any]]:
        cached = self._lists.get(key)
        if cached is None:
            cached = list(await self._mine(method, _pool=_pool, **kwargs) or [])
            self._lists.set(key, cached)
        return cached

    def _rejecting(self) -> bool:
        return time.monotonic() < self._rejected_until

    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """Search, radio, browsing: with the account, or without it while YouTube Music
        rejects the account (a bad sign-in must never stop "play ...")."""
        self._refresh_browser_client()
        if self._anon is not None and self._rejecting():
            return await self._run(self._anon, CALL_TIMEOUT, method, *args, **kwargs)
        t0 = time.monotonic()
        try:
            return await self._run(self._yt, CALL_TIMEOUT, method, *args, **kwargs)
        except Exception as exc:
            if self._anon is None or not _rejected(exc):
                raise
            left = max(RETRY_MIN, CALL_TIMEOUT + RETRY_GRACE - (time.monotonic() - t0))
            # If this fails too, it wasn't the sign-in: that error goes up, nothing is switched.
            result = await self._run(self._anon, left, method, *args, **kwargs)
            self._reject(exc)
            return result

    async def _mine(self, method: str, *args: Any, _pool: Any = None,
                    **kwargs: Any) -> Any:
        """Your library, likes, mixes and history: only with the account."""
        self._refresh_browser_client()
        try:
            return await self._run(self._yt, CALL_TIMEOUT, method, *args,
                                   _pool=_pool, **kwargs)
        except Exception as exc:
            if not (self._signed_in and _rejected(exc)):
                raise
            self._reject(exc)
            raise SignInRejected(self.rejection) from exc

    def _reject(self, exc: BaseException) -> None:
        first = self.rejection is None or not self._rejecting()
        self.rejection = _why(exc)
        self._rejected_until = time.monotonic() + REJECTED_FOR
        if first:
            log.warning(
                "YouTube Music rejected the signed-in account (%s); search and radio carry on "
                "without it. Run `echo-tunes doctor` to see why.",
                self.rejection,
            )

    async def _run(
        self, client: Any, seconds: float, method: str, /, *args: Any,
        _pool: Any = None, **kwargs: Any
    ) -> Any:
        """``client.method(*args, **kwargs)`` in the pool, within ``seconds`` (positional-only:
        ytmusicapi methods take keywords such as ``limit``)."""
        loop = asyncio.get_running_loop()
        fn = getattr(client, method)
        async with asyncio.timeout(seconds):
            return await loop.run_in_executor(_pool or self._pool,
                                              lambda: fn(*args, **kwargs))

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._lib_pool.shutdown(wait=False, cancel_futures=True)
