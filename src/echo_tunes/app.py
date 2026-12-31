"""HTTP endpoints: ``POST /alexa`` for the skill, ``GET /stream/…`` for audio, ``/healthz``."""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import time
import urllib.request
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from echo_tunes import __version__, tokens
from echo_tunes.cache import BoundedTTLCache
from echo_tunes.alexa.skill import Skill, SkillConfig
from echo_tunes.alexa.verify import MAX_BODY_BYTES, AlexaVerifier, RequestRejected
from echo_tunes.checks import TEST_SONG, run_checks, summary
from echo_tunes.config import Settings
from echo_tunes.dashboard import DashboardDeps
from echo_tunes.google_login import GoogleLogin
from echo_tunes.health import memory_mb
from echo_tunes.history import History
from echo_tunes.metrics import METRICS
from echo_tunes.music import account
from echo_tunes.music.catalog import YTMusicCatalog
from echo_tunes.music.resolver import Resolver
from echo_tunes.music.youtube import YouTubeSearch
from echo_tunes.player.store import StateStore
from echo_tunes.stream import MAX_STREAMS, AudioResponse, StreamError, StreamRelay

log = logging.getLogger(__name__)

BODY_READ_TIMEOUT = 10.0  # seconds to receive a whole /alexa request (Alexa sends it at once)
LOG_EVERY = 10.0  # at most one "rejected" line per reason this often
COVER_DEADLINE = 10.0  # total seconds for cover download + ffmpeg (thread cannot be cancelled)
COVER_MAX_BYTES = 2_000_000  # a 480x360 thumbnail is tens of KB; cap runaway reads


def _declared_too_large(declared: str | None, limit: int) -> bool:
    """True if a Content-Length header is malformed or over ``limit``.

    Digit length is capped before int(): a header with >4300 digits would
    otherwise raise ValueError and turn a bad request into a 500.
    """
    if declared is None:
        return False
    text = declared.strip()
    if not text.isascii() or not text.isdigit() or len(text) > 18:
        return True
    return int(text) > limit


class _CoverCropError(RuntimeError):
    """The thumbnail downloaded but could not be square-cropped."""


def _make_cover(
    video_id: str,
    *,
    opener=None,  # type: ignore[no-untyped-def]
    runner=None,  # type: ignore[no-untyped-def]
    deadline_seconds: float = COVER_DEADLINE,
    max_bytes: int = COVER_MAX_BYTES,
) -> tuple[bytes, bool]:
    """Download the thumbnail and square-crop it; (bytes, cropped_ok).

    Runs in a thread that cannot be cancelled, so it enforces its own
    total deadline (download + ffmpeg share one budget, checked between
    read chunks so a slow-drip upstream cannot stretch it) and caps how
    many bytes it will read or return.
    """
    opener = opener or urllib.request.urlopen
    runner = runner or subprocess.run
    deadline = time.monotonic() + deadline_seconds
    url = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    with opener(url, timeout=min(4.0, max(0.1, deadline - time.monotonic()))) as resp:
        headers = getattr(resp, "headers", None)
        declared = headers.get("Content-Length") if headers is not None else None
        if declared is not None and _declared_too_large(declared, max_bytes):
            raise ValueError("cover thumbnail too large")
        chunks: list[bytes] = []
        total = 0
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("cover download exceeded its deadline")
            chunk = resp.read(min(64 * 1024, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("cover thumbnail too large")
            chunks.append(chunk)
    raw = b"".join(chunks)
    remaining = deadline - time.monotonic()
    if remaining <= 0.2:
        # Never serve the raw 4:3 thumbnail: on the Echo Show it renders
        # with bars and a giant blurred backdrop (the bug the square
        # cover exists to fix). Fail instead; the endpoint negatively
        # caches it so we don't retry ffmpeg on every play.
        raise TimeoutError("cover crop exceeded its deadline")
    try:
        out = runner(
            ["ffmpeg", "-v", "error", "-i", "pipe:0",
             "-vf", "crop=min(iw\\,ih)*0.75:min(iw\\,ih)*0.75,scale=720:720",
             "-f", "mjpeg", "pipe:1"],
            input=raw, capture_output=True, timeout=min(6.0, remaining),
        )
    except subprocess.TimeoutExpired as exc:
        # Transient (slow machine/upstream), not an unusable thumbnail:
        # TimeoutError is not negatively cached by the endpoint, unlike
        # _CoverCropError -- a hiccup must not hide the cover for 1 h.
        raise TimeoutError("cover crop exceeded its deadline") from exc
    if out.returncode == 0 and out.stdout and len(out.stdout) <= max_bytes:
        return out.stdout, True
    raise _CoverCropError("cover crop failed")


class RateLimitedLog:
    """Logs a warning at most once per ``every`` seconds per key, counting what it skipped, so
    a flood of bogus requests can't fill the disk with log lines."""

    def __init__(self, every: float = LOG_EVERY, clock: Callable[[], float] = time.monotonic):
        self._every, self._clock = every, clock
        self._last: dict[str, float] = {}  # keys are fixed reasons: bounded
        self._skipped: dict[str, int] = {}

    def warning(self, key: str, msg: str, *args: object) -> None:
        now = self._clock()
        if now - self._last.get(key, -self._every) < self._every:
            self._skipped[key] = self._skipped.get(key, 0) + 1
            return
        self._last[key] = now
        skipped = self._skipped.pop(key, 0)
        if skipped:
            log.warning(msg + " (and %d more like it since the last message)", *args, skipped)
        else:
            log.warning(msg, *args)


@dataclass(slots=True)
class Services:
    skill: Skill
    verifier: AlexaVerifier
    relay: StreamRelay
    stream_secret: bytes
    dashboard: DashboardDeps | None = None


def build_services(settings: Settings) -> tuple[Services, list[object]]:
    """Create the real services; also returns things that must be closed on shutdown."""
    resolver = Resolver(
        workers=settings.resolver_workers,
        tasks_per_worker=settings.resolver_tasks_per_worker,
        cookies=settings.ytdlp_cookies,
        cache_dir=settings.data_dir / "yt-dlp-cache",
    )
    store = StateStore(settings.data_dir / "players.sqlite3")
    history = History(settings.data_dir / "history.sqlite3", settings.history_days)
    # Song bodies get one connection per open stream (capped by StreamSlots); the readiness
    # probes that start each song have their own small pool so open streams can't block them.
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(15.0, connect=5.0),
        limits=httpx.Limits(max_connections=MAX_STREAMS, max_keepalive_connections=4),
        follow_redirects=True,
    )
    probe_client = httpx.AsyncClient(
        timeout=httpx.Timeout(10.0, connect=5.0),
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=2),
        follow_redirects=True,
    )
    oauth_client = account.load_client(
        settings.data_dir, settings.google_client_id, settings.google_client_secret
    )
    yt, signed_in = account.make_client(
        settings.data_dir, settings.language, settings.location, oauth_client
    )
    catalog = YTMusicCatalog(
        yt,
        signed_in,
        send_history=settings.send_history,
        youtube=YouTubeSearch(resolver.search),
        # Search and radio carry on without the account if YouTube Music rejects it.
        anonymous=account.anonymous_client(settings.language, settings.location)
        if signed_in
        else None,
    )
    skill = Skill(
        SkillConfig(
            base_url=settings.base_url,
            stream_secret=settings.stream_secret,
            stream_ttl_seconds=settings.stream_link_ttl_hours * 3600,
            radio_length=settings.radio_length,
            max_queue=settings.max_queue,
        ),
        catalog=catalog,
        resolver=resolver,
        store=store,
        history=history,
    )
    _register_gauges(store, history, lambda: catalog.signed_in)
    password = (
        settings.dashboard_password.get_secret_value() if settings.dashboard_password else None
    )
    relay = StreamRelay(resolver, client, probe_client)
    google = _google_login(settings) if password else None
    services = Services(
        skill=skill,
        verifier=AlexaVerifier(settings.skill_ids),
        relay=relay,
        stream_secret=settings.stream_secret,
        dashboard=DashboardDeps(
            store=store,
            history=history,
            signed_in=lambda: catalog.signed_in,
            device_names=settings.device_names,
            password=password or None,
            session_days=settings.dashboard_session_days,
            api_token=(
                settings.dashboard_api_token.get_secret_value()
                if settings.dashboard_api_token
                else None
            ),
            session_secret=settings.session_secret,
            sessions_file=settings.data_dir / "sessions.json",
            google=google,
            public_origin=settings.base_url,
            allowed_hosts=frozenset(
                [*settings.dashboard_hosts, (settings.public_url.host or "").lower()]
            ),
            run_checks=lambda: _setup_checks(settings, catalog, resolver, password, oauth_client),
            test_play=lambda: _test_play(skill),
            catalog=catalog,
            skill=skill,
            cut_stream=relay.slots.cut,
            experimental_skip=settings.experimental_skip,
            location=settings.location,
            app_name=settings.app_name,
            app_color=settings.app_color,
            app_icon=settings.app_icon,
        ),
    )
    closables: list[object] = [resolver, store, history, client, probe_client, services.verifier]
    return services, [*closables, catalog, *([google] if google is not None else [])]


def _google_login(settings: Settings) -> GoogleLogin | None:
    """Google sign-in for the dashboard, when emails are listed and an OAuth client exists."""
    if not settings.dashboard_google_emails:
        return None
    client = account.load_client(
        settings.data_dir, settings.google_client_id, settings.google_client_secret
    )
    if client is None:
        log.warning(
            "ECHO_TUNES_DASHBOARD_GOOGLE_EMAILS is set but there's no Google OAuth client: "
            "set ECHO_TUNES_GOOGLE_CLIENT_ID/SECRET or run `echo-tunes login` (see "
            "docs/GOOGLE_SIGN_IN.md). Google sign-in is off; the password still works."
        )
        return None
    return GoogleLogin(
        client.client_id, client.client_secret, frozenset(settings.dashboard_google_emails)
    )


async def _setup_checks(
    settings: Settings,
    catalog: YTMusicCatalog,
    resolver: Resolver,
    password: str | None,
    oauth_client: account.ClientSecrets | None = None,
) -> dict[str, Any]:
    async def resolve(video_id: str) -> tuple[str, dict[str, str]]:
        src = await resolver.get(video_id)
        return src.url, src.headers

    checks = await run_checks(
        settings,
        search=catalog.search_song,
        resolve=resolve,
        signed_in=catalog.signed_in,
        last_alexa=METRICS.last_alexa_at,
        password_set=bool(password),
        library=catalog.liked_songs,
        diagnose=lambda: account.diagnose(settings.data_dir, oauth_client),
    )
    return summary(checks)


def _test_play(skill: Skill) -> dict[str, Any]:
    """A 10-minute link to a test song, played by the browser through the public address."""
    return {
        "url": skill.stream_url(TEST_SONG, ttl_seconds=600),
        "title": "Never Gonna Give You Up",
        "artist": "Rick Astley",
        "note": "Plays through YouTube, this server and your public address, like an Echo would.",
    }


def _register_gauges(store: StateStore, history: History, signed_in: Callable[[], bool]) -> None:
    def playing() -> float:
        now = time.time()
        return sum(1 for _, st, up in store.all() if st.playing and now - up < 6 * 3600)

    METRICS.add_gauge("echo_tunes_echos_known", "Echos with a saved queue", store.count)
    METRICS.add_gauge("echo_tunes_echos_playing", "Echos playing right now", playing)
    METRICS.add_gauge("echo_tunes_history_plays", "Plays kept in the history", history.count)
    METRICS.add_gauge(
        "echo_tunes_history_retention_days", "Days of history kept", lambda: history.days
    )
    METRICS.add_gauge(
        "echo_tunes_youtube_music_signed_in", "1 if signed in to YouTube Music",
        lambda: 1.0 if signed_in() else 0.0,
    )  # fmt: skip


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    closers: list[object] = []

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal services
        if services is None:
            services, made = build_services(settings or Settings())  # type: ignore[call-arg]
            closers.extend(made)
        app.state.services = services
        log.info("echo-tunes %s ready", __version__)
        yield
        for item in closers:
            close = getattr(item, "aclose", None) or getattr(item, "close", None)
            if close is not None:
                result = close()
                if asyncio.iscoroutine(result):
                    await result

    app = FastAPI(
        title="echo-tunes",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    def svc(request: Request) -> Services:
        return request.app.state.services  # type: ignore[no-any-return]

    rejections = RateLimitedLog()

    def refuse(reason: str, detail: str) -> JSONResponse:
        rejections.warning(reason, "rejected a request to /alexa: %s", detail)
        METRICS.alexa_rejected.labels(reason).inc()
        return JSONResponse({"error": "bad request"}, status_code=400)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"name": "echo-tunes", "status": "running"}

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        # Public: no version number (the private dashboard's /api/health has it).
        return {"status": "ok", "memory_mb": memory_mb()}


    # Bounded LRU+TTL: evict the oldest cover only, never clear the whole
    # cache at once (that made every cover re-download after the 201st).
    _cover_cache: BoundedTTLCache[str, bytes] = BoundedTTLCache(200, ttl=86400)
    _cover_bad: BoundedTTLCache[str, bool] = BoundedTTLCache(200, ttl=3600)
    _cover_sem = asyncio.Semaphore(3)  # bound download+ffmpeg fan-out
    _cover_inflight: dict[str, asyncio.Task] = {}  # dedupe concurrent same-cover work

    @app.get("/cover/{video_id}.jpg")
    async def cover(video_id: str) -> Response:
        # Local patch: square-cropped cover (YouTube thumbs are 4:3 with bars).
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,20}", video_id):
            return Response(status_code=404)
        if _cover_bad.get(video_id):
            return Response(status_code=404)
        cached = _cover_cache.get(video_id)
        if cached is not None:
            return Response(cached, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        import asyncio as _a
        def _make() -> tuple[bytes, bool]:
            return _make_cover(video_id)
        async def _produce() -> tuple[int, bytes | None]:
            try:
                async with _a.timeout(3):
                    await _cover_sem.acquire()
            except TimeoutError:
                return 503, None
            # Total deadline for download+ffmpeg. A thread cannot be
            # cancelled, so on timeout/cancellation the semaphore is released
            # only when the thread actually finishes (callback), not here:
            # releasing early would let orphaned threads/ffmpeg pile up past
            # the limit the semaphore exists to enforce.
            future = _a.ensure_future(_a.to_thread(_make))
            defer_release = False
            def _release_when_done(fut: _a.Future) -> None:
                if not fut.cancelled():
                    fut.exception()  # retrieve, so it isn't logged as unhandled
                _cover_sem.release()
            try:
                data, cropped = await _a.wait_for(_a.shield(future), timeout=11)
            except TimeoutError:
                defer_release = True
                future.add_done_callback(_release_when_done)
                return 504, None
            except _a.CancelledError:
                defer_release = True
                future.add_done_callback(_release_when_done)
                raise
            except Exception as exc:
                if getattr(exc, "code", None) == 404:
                    _cover_bad.set(video_id, True)
                    return 404, None
                if isinstance(exc, _CoverCropError) or isinstance(exc, ValueError) \
                        or getattr(exc, "code", None) in (403, 410) \
                        or (isinstance(getattr(exc, "code", None), int)
                            and 500 <= exc.code < 600):
                    # Deterministic failure (crop impossible, thumbnail
                    # too large, ytimg 403/410/5xx): negatively cache
                    # (1 h) instead of re-downloading on every play,
                    # and never fall back to serving the raw bytes.
                    # Timeout/network hiccups stay uncached (above).
                    _cover_bad.set(video_id, True)
                return 502, None
            finally:
                if not defer_release:
                    _cover_sem.release()
            if not cropped:
                # Defensive: _make_cover raises on crop failure now, but
                # a raw thumbnail must never be served as the cover.
                _cover_bad.set(video_id, True)
                return 502, None
            _cover_cache.set(video_id, data)
            return 200, data
        task = _cover_inflight.get(video_id)
        if task is not None and task.done():
            # Finished but its cleanup callback hasn't run yet: don't hand a
            # new request the stale result (possibly a transient 502/503).
            _cover_inflight.pop(video_id, None)
            task = None
        if task is None:
            task = _a.ensure_future(_produce())
            _cover_inflight[video_id] = task
            task.add_done_callback(
                lambda _t, v=video_id: _cover_inflight.pop(v, None)
                if _cover_inflight.get(v) is _t else None)
        status, data = await _a.shield(task)
        if data is None:
            return Response(status_code=status)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/alexa")
    async def alexa(request: Request) -> Response:
        declared = request.headers.get("content-length")
        if _declared_too_large(declared, MAX_BODY_BYTES):
            return refuse("too_large", "request too large")
        # Read in pieces and stop at the limit: a chunked request has no Content-Length,
        # and the header can't be trusted anyway. And within a time limit: a client sending
        # a byte now and then would otherwise hold the connection forever.
        body = bytearray()
        try:
            async with asyncio.timeout(BODY_READ_TIMEOUT):
                async for chunk in request.stream():
                    body += chunk
                    if len(body) > MAX_BODY_BYTES:
                        return refuse("too_large", "request too large")
        except TimeoutError:
            return refuse("slow_body", "the request body arrived too slowly")
        s = svc(request)
        try:
            envelope = await s.verifier.verify_async(dict(request.headers), bytes(body))
        except RequestRejected as exc:
            return refuse(exc.reason, str(exc))
        METRICS.alexa_request(str((envelope.get("request") or {}).get("type", "")))
        return JSONResponse(await s.skill.handle(envelope))

    @app.api_route("/stream/{token}.m4a", methods=["GET", "HEAD"])
    async def stream(token: str, request: Request) -> Response:
        s = svc(request)
        try:
            video_id = tokens.check(s.stream_secret, token)
        except tokens.BadToken:
            METRICS.streams.labels("bad_link").inc()
            return Response(status_code=404)
        refused = s.relay.slots.acquire(token)
        if refused == "cut":
            METRICS.streams.labels("cut").inc()
            return Response(status_code=410)
        if refused:
            METRICS.streams.labels("too_many").inc()
            log.warning("refused a stream for %s: %s", video_id, refused)
            status = 503 if refused == "busy" else 429
            return Response(status_code=status, headers={"Retry-After": "5"})
        try:
            source, rng = await s.relay.open(video_id, request.headers.get("range"))
        except StreamError as exc:
            s.relay.slots.release(token)
            log.warning("stream %s: %s", video_id, exc)
            METRICS.streams.labels("range_error" if exc.status == 416 else "youtube_error").inc()
            headers = None
            if exc.status == 416:  # RFC 9110: say how big the file is
                headers = {"Content-Range": f"bytes */{exc.total if exc.total else '*'}"}
            return Response(status_code=exc.status, headers=headers)
        except BaseException as exc:
            s.relay.slots.release(token)
            if not isinstance(exc, Exception):
                raise
            log.exception("could not open stream for %s", video_id)
            METRICS.streams.labels("error").inc()
            return Response(status_code=502)
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(rng.length),
            "Cache-Control": "no-store",
        }
        status = 200
        if rng.partial:
            status = 206
            headers["Content-Range"] = f"bytes {rng.start}-{rng.end}/{rng.total}"
        if request.method == "HEAD":
            s.relay.slots.release(token)
            METRICS.streams.labels("ok").inc()
            return Response(status_code=status, headers=headers, media_type=source.mime)
        return AudioResponse(
            s.relay.body(source, rng, video_id),
            length=rng.length,
            on_close=lambda: s.relay.slots.release(token),
            abort=s.relay.slots.abort_event(token),
            status_code=status,
            headers=headers,
            media_type=source.mime,
        )

    return app
