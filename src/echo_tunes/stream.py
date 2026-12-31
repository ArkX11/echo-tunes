"""Relays audio from YouTube to the Echo.

The Echo needs a stable HTTPS link on port 443, but YouTube's links are short-lived, tied to this
server's IP and only start working a couple of seconds after they are issued. So the Echo gets a
signed link to this server, and the bytes are passed through in small chunks: a song is never
held in memory, and when the Echo disconnects the upstream download stops too.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace as _dc_replace

import httpx
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from echo_tunes.cache import BoundedTTLCache
from echo_tunes.metrics import METRICS
from echo_tunes.music.resolver import AudioResolver, AudioSource

log = logging.getLogger(__name__)

CHUNK = 64 * 1024  # bytes handed to the Echo at a time
UPSTREAM_SPAN = 8 * 1024 * 1024  # bytes asked of YouTube per request (it throttles huge ranges)
WARMUP_SECONDS = 8.0  # how long a fresh YouTube link may answer 403 before it works
RETRY_EVERY = 0.3
MAX_RETRIES = 3  # network errors in a row tolerated before giving up
SEND_TIMEOUT = 30.0  # a client that reads nothing for this long is dropped
# A client that reads, but only a trickle, would hold its slot for the whole song: after a
# grace period, each RATE_WINDOW must move at least MIN_RATE bytes per second on average.
# Lenient: an Echo reads in bursts and at least at the song's bitrate (128 kbps = 16 KB/s).
RATE_GRACE = 30.0
RATE_WINDOW = 60.0
MIN_RATE = 4 * 1024
MAX_STREAMS = 24  # open audio streams in total (each holds one connection to YouTube)
MAX_STREAMS_PER_LINK = 3  # an Echo opens one or two per song; more is someone else
CLEANUP_TIMEOUT = 2.0  # cap on awaiting read/send/close tasks while finishing a stream
PROGRESS_PER_RETRY = 512 * 1024  # good bytes that earn back one error/refresh retry
MAX_FILE_SIZE = 10**12  # sanity cap for a reported audio size (1 TB is not a song)


def _retry_after(value: str | None, default: float, cap: float = 5.0) -> float:
    """Parse a Retry-After header; garbage (incl. nan/inf, which float() accepts
    and asyncio.sleep() rejects) falls back to ``default``."""
    try:
        delay = float(value) if value is not None else default
    except ValueError:
        return default
    if not math.isfinite(delay):
        return default
    return min(max(delay, default), cap)


class StreamSlots:
    """Caps open streams in total and per stream link, so one leaked link can't use them all."""

    def __init__(self, total: int = MAX_STREAMS, per_link: int = MAX_STREAMS_PER_LINK) -> None:
        self.total, self.per_link = total, per_link
        self._open: dict[str, int] = {}
        self.count = 0
        # Songs whose streams were cut on purpose ("skip now"): refused for a short while so
        # the Echo gives up on them instead of resuming with a Range request.
        self._cut: BoundedTTLCache[str, bool] = BoundedTTLCache(64, ttl=30)
        self._abort: dict[str, asyncio.Event] = {}

    def acquire(self, key: str) -> str | None:
        """None if a slot was taken, else why not ("busy" or "link")."""
        # Cut first: a song cut on purpose must be refused as "cut" even
        # when the server is also busy/full -- otherwise busy/link invites
        # the Echo to retry the very song skip told it to abandon.
        if self._cut.get(key.split(".", 1)[0]):
            return "cut"
        if self.count >= self.total:
            return "busy"
        if self._open.get(key, 0) >= self.per_link:
            return "link"
        self._open[key] = self._open.get(key, 0) + 1
        self._abort.setdefault(key, asyncio.Event())
        self.count += 1
        return None

    def abort_event(self, key: str) -> asyncio.Event:
        return self._abort.setdefault(key, asyncio.Event())

    def cut(self, video_id: str) -> int:
        """Stop every open stream of this song and refuse new ones for a while."""
        self._cut.set(video_id, True)
        hit = 0
        for key, event in self._abort.items():
            if key.split(".", 1)[0] == video_id:
                event.set()
                hit += 1
        return hit

    def release(self, key: str) -> None:
        if key not in self._open:
            return  # unknown/double release: never steal another stream's slot
        n = self._open[key] - 1
        if n > 0:
            self._open[key] = n
        else:
            self._open.pop(key, None)
            self._abort.pop(key, None)
        self.count = max(0, self.count - 1)


class AudioResponse(StreamingResponse):
    """A streaming response that drops clients which stop reading, and never sends a short body.

    uvicorn has no write timeout: a client that opens a stream and never reads would hold its
    YouTube connection forever. And when YouTube ends a song early, finishing the response
    would contradict the Content-Length already sent; leaving it unfinished makes the server
    close the connection, which the Echo treats as a network error and retries with a Range.
    """

    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        length: int,
        on_close: Callable[[], None],
        abort: asyncio.Event | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(content, **kwargs)  # type: ignore[arg-type]
        self._length = length
        self._abort = abort
        self._on_close = on_close
        self.outcome = "ok"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except BaseException as exc:
            # A failure must not be counted as "ok" in the metrics.
            if self.outcome == "ok":
                self.outcome = (
                    "client_gone"
                    if isinstance(exc, (asyncio.CancelledError, OSError))
                    else "error"
                )
            raise
        finally:
            self._on_close()
            METRICS.streams.labels(self.outcome).inc()

    async def stream_response(self, send: Send) -> None:
        await send(
            {"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers}
        )
        sent = 0
        body = self.body_iterator
        started = time.monotonic()
        window_at, window_sent = started + RATE_GRACE, 0  # the first window starts after grace
        upstream_wait = 0.0  # time spent waiting on YouTube, not on the client
        # Persistent read task: polling with wait_for would CANCEL __anext__ after 1s,
        # which kills the async generator (and the song) whenever upstream pauses >1s
        # (e.g. during a 403 link refresh). asyncio.wait only observes the task.
        read_task: asyncio.Task[bytes] | None = asyncio.ensure_future(body.__anext__())
        send_task: asyncio.Task[None] | None = None
        try:
            while True:
                if self._abort is not None and self._abort.is_set():
                    self.outcome = "cut"
                    return
                assert read_task is not None
                wait_started = time.monotonic()
                done, _ = await asyncio.wait({read_task}, timeout=0.25)
                # Rate-limiting judges the *client's* reading speed: pauses
                # upstream (link refresh, slow YouTube) must not count
                # against it, or a healthy Echo gets dropped mid-song.
                upstream_wait += time.monotonic() - wait_started
                if not done:
                    continue  # upstream paused; the read task is untouched
                try:
                    chunk = read_task.result()
                except StopAsyncIteration:
                    read_task = None
                    break
                read_task = asyncio.ensure_future(body.__anext__())
                # Send with abort polling: a cut must land even if the client
                # stopped reading and send() is blocked.
                send_task = asyncio.ensure_future(
                    send({"type": "http.response.body", "body": chunk, "more_body": True})
                )
                send_deadline = time.monotonic() + SEND_TIMEOUT
                while True:
                    done, _ = await asyncio.wait({send_task}, timeout=0.25)
                    if done:
                        send_task.result()  # propagate client-gone errors
                        break
                    if self._abort is not None and self._abort.is_set():
                        send_task.cancel()
                        self.outcome = "cut"
                        return
                    if time.monotonic() >= send_deadline:
                        send_task.cancel()
                        log.info("dropping a stream whose client stopped reading")
                        self.outcome = "client_stalled"
                        return
                sent += len(chunk)
                now = time.monotonic() - upstream_wait  # effective client time
                if now >= window_at + RATE_WINDOW:
                    if (sent - window_sent) / (now - window_at) < MIN_RATE:
                        log.info("dropping a stream whose client reads too slowly")
                        self.outcome = "client_stalled"
                        return
                    window_at, window_sent = now, sent
                elif now < window_at:
                    window_sent = sent  # still in the grace period
        except (asyncio.CancelledError, OSError):
            self.outcome = "client_gone"
            raise
        except BaseException:
            if self.outcome == "ok":
                self.outcome = "error"  # never report a failure as ok
            raise
        finally:
            # Await cancelled tasks before returning (and before on_close
            # frees the slot), but cap the whole cleanup: a task that
            # swallows cancellation must not hold the response (and slot)
            # hostage. asyncio.wait observes without propagating cancels.
            cleanup_deadline = time.monotonic() + CLEANUP_TIMEOUT
            pending: list[asyncio.Task] = []  # type: ignore[type-arg]
            for task in (read_task, send_task):
                if task is None:
                    continue
                if not task.done():
                    task.cancel()
                    pending.append(task)
                elif not task.cancelled():
                    task.exception()  # retrieve (e.g. StopAsyncIteration)
            if pending:
                await asyncio.wait(
                    pending, timeout=max(0.0, cleanup_deadline - time.monotonic())
                )
                for task in pending:
                    if task.done() and not task.cancelled():
                        task.exception()  # mark retrieved
                    elif not task.done():
                        log.warning("stream cleanup task still running after %.1fs",
                                    CLEANUP_TIMEOUT)
            # If the read task is stuck, the generator is still owned by
            # it and aclose() would fail; skip it (never `return` here:
            # that would swallow an exception being propagated).
            if read_task is None or read_task.done():
                close_task = asyncio.ensure_future(body.aclose())  # type: ignore[attr-defined]
                done, _ = await asyncio.wait(
                    {close_task}, timeout=max(0.0, cleanup_deadline - time.monotonic())
                )
                if not done:
                    close_task.cancel()
                    log.warning("stream body close exceeded cleanup cap")
                elif not close_task.cancelled():
                    exc = close_task.exception()
                    if exc is not None:
                        log.warning("stream body close failed: %r", exc)
        if sent < self._length:
            self.outcome = "cut_short"
            return  # unfinished on purpose (see the class docstring)
        await send({"type": "http.response.body", "body": b"", "more_body": False})


class StreamError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        total: int | None = None,
        upstream_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.total = total  # the file's size, for a 416's Content-Range
        self.upstream_status = upstream_status  # YouTube's status, if any


@dataclass(frozen=True, slots=True)
class ByteRange:
    start: int
    end: int  # inclusive
    total: int
    partial: bool

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def parse_range(header: str | None, total: int) -> ByteRange:
    """Interpret a client Range header against a file of ``total`` bytes (RFC 9110 §14).

    Anything we don't understand (another unit, several ranges, bad syntax, last < first) is
    ignored and the whole file is sent, as the RFC asks; only a well-formed range that misses
    the file entirely is a 416.
    """
    whole = ByteRange(0, total - 1, total, partial=False)
    if not header:
        return whole
    unit, sep, spec = header.partition("=")
    spec = spec.strip()
    if not sep or unit.strip().lower() != "bytes" or "," in spec:
        return whole
    first, dash, last = spec.partition("-")
    first, last = first.strip(), last.strip()
    if not dash or not (first or last):
        return whole
    if not (first.isascii() and last.isascii()):
        return whole
    if (first and not first.isdigit()) or (last and not last.isdigit()):
        return whole
    def _num(text: str) -> int:
        # Cap absurd digit strings: int() raises past ~4300 digits, and any value
        # this large behaves the same against a real file size.
        return int(text) if len(text) <= 18 else 10**18

    if not first:  # suffix range: the last N bytes
        n = _num(last)
        if n == 0 or total == 0:
            raise StreamError(416, "range not satisfiable", total)
        return ByteRange(max(0, total - n), total - 1, total, partial=True)
    start = _num(first)
    if last and _num(last) < start:
        return whole  # invalid, so ignored
    if start >= total:
        raise StreamError(416, "range not satisfiable", total)
    end = min(_num(last) if last else total - 1, total - 1)
    return ByteRange(start, end, total, partial=True)


def _parse_content_range(value: str | None) -> tuple[int, int, int | None] | None:
    """Parse ``bytes start-end/total`` (total may be ``*``); None if malformed.

    Digit length is capped before int() (>4300 digits raises ValueError),
    and absurd totals are rejected instead of trusted.
    """
    if not value:
        return None
    unit, sep, spec = value.partition(" ")
    rng, slash, total = spec.partition("/")
    first, dash, last = rng.partition("-")
    if not sep or unit.strip().lower() != "bytes" or not slash or not dash:
        return None
    first, last, total = first.strip(), last.strip(), total.strip()
    if not (first.isascii() and last.isascii() and total.isascii()):
        return None
    if not first.isdigit() or not last.isdigit() or len(first) > 18 or len(last) > 18:
        return None
    start, end = int(first), int(last)
    if end < start:
        return None
    if total == "*":
        return start, end, None
    if not total.isdigit() or len(total) > 18:
        return None
    size = int(total)
    if size <= 0 or size > MAX_FILE_SIZE or end >= size:
        return None
    return start, end, size


def _header_size(headers: httpx.Headers) -> int | None:
    """File size from a probe response's Content-Range/Content-Length.

    If Content-Range is present it is the only trustworthy size: with a
    ``*`` total, Content-Length is just the probed range's length (the
    probe asks bytes=0-0, so 1) -- trusting it would learn a 1-byte song.
    """
    if headers.get("content-range") is not None:
        parsed = _parse_content_range(headers.get("content-range"))
        return parsed[2] if parsed is not None else None
    declared = (headers.get("content-length") or "").strip()
    if declared.isascii() and declared.isdigit() and len(declared) <= 18:
        size = int(declared)
        if 0 < size <= MAX_FILE_SIZE:
            return size
    return None


class StreamRelay:
    def __init__(
        self,
        resolver: AudioResolver,
        client: httpx.AsyncClient,
        probe_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._resolver = resolver
        self._client = client  # song bodies: one connection per open stream
        # Readiness and size probes use their own pool, so streams in progress can never
        # starve the start of a new song.
        self._probe_client = probe_client or client
        self.slots = StreamSlots()

    async def open(self, video_id: str, range_header: str | None) -> tuple[AudioSource, ByteRange]:
        """Resolve the song and make sure YouTube will serve it, before sending any headers."""
        for attempt in range(2):
            try:
                source = await self._resolver.get(video_id)
                if source.size is None:
                    source = await self._learn_size(video_id, source)
                else:
                    # The resolver's cached size can be stale (different
                    # format than the link now serves): the probe's
                    # Content-Range total is the real file. Adopt it
                    # BEFORE parse_range, or a Range past the real EOF
                    # is promised instead of a clean 416 and the body
                    # cuts short on every retry.
                    resp = await self._wait_until_ready(video_id, source)
                    source = self._adopt_probe_size(video_id, source, resp)
                assert source.size is not None
                rng = parse_range(range_header, source.size)
                return source, rng
            except StreamError as exc:
                # A cached link that YouTube now refuses (403/410) is dead,
                # not warming up: drop it and re-resolve once before giving
                # up, instead of failing the song on a stale link.
                if attempt == 0 and exc.upstream_status in (403, 410):
                    log.info("link for %s refused (%s) at open; re-resolving once",
                             video_id, exc.upstream_status)
                    self._resolver.invalidate(video_id)
                    continue
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    async def body(
        self, source: AudioSource, rng: ByteRange, video_id: str = ""
    ) -> AsyncIterator[bytes]:
        """Yield the requested bytes, fetching from YouTube in bounded spans."""
        pos = rng.start
        # Token buckets, not counters reset by a fixed run: each error or
        # link refresh costs one token, and good bytes earn tokens back in
        # proportion to progress (PROGRESS_PER_RETRY bytes = one token, up
        # to the cap). A 1-byte-then-close trickle earns ~nothing and dies
        # after MAX_RETRIES; a song that keeps delivering hundreds of KB
        # between blips keeps going, without banking unlimited retries.
        error_budget = float(MAX_RETRIES)
        refresh_budget = float(MAX_RETRIES)
        refreshed = 0  # consecutive refreshes, for the backoff delay
        while pos <= rng.end:
            # A refreshed link may be a different format with a different
            # size: never ask past the new source's end (the client was
            # promised rng.length bytes; if the new file is shorter the
            # body simply ends short and the Echo re-ranges).
            if source.size is not None and pos >= source.size:
                log.warning("refreshed source for %s ends at %d, at byte %d",
                            video_id or "?", source.size, pos)
                return
            span_end = min(rng.end, pos + UPSTREAM_SPAN - 1)
            if source.size is not None:
                span_end = min(span_end, source.size - 1)
            headers = {**source.headers, "Range": f"bytes={pos}-{span_end}"}
            refresh: tuple[int, float] | None = None
            try:
                async with self._client.stream("GET", source.url, headers=headers) as resp:
                    if (resp.status_code in (403, 410, 429) or resp.status_code >= 500) and refresh_budget >= 1:
                        # Link expired / rate-limited / upstream error mid-song:
                        # refresh the link (bounded) and carry on from the same
                        # byte. Only note it here: sleeping/resolving inside the
                        # `async with` would hold this pool connection (body
                        # unread) for the whole refresh, starving other streams.
                        delay = 0.5 * (refreshed + 1)
                        if resp.status_code == 429:
                            delay = _retry_after(resp.headers.get("retry-after"), delay)
                        refresh = (resp.status_code, delay)
                    elif resp.status_code not in (200, 206):
                        log.warning("YouTube answered %s mid-stream", resp.status_code)
                        if video_id:
                            self._resolver.invalidate(video_id)
                        return
                    else:
                        # A 200 ignores Range and sends from byte 0: skip to pos and
                        # use the body instead of aborting the song.
                        skip = pos if resp.status_code == 200 else 0
                        if resp.status_code == 206:
                            # Validate Content-Range before yielding a
                            # single byte: a misaligned body would corrupt
                            # the audio silently. Start before pos is
                            # skippable; start after pos leaves a gap no
                            # retry of this link can fill, so refresh.
                            parsed = _parse_content_range(
                                resp.headers.get("content-range"))
                            if parsed is None or parsed[0] > pos or parsed[1] < pos:
                                log.warning(
                                    "YouTube answered 206 with bad Content-Range %r at byte %d",
                                    resp.headers.get("content-range"), pos)
                                if refresh_budget < 1:
                                    return
                                refresh = (206, RETRY_EVERY)
                                skip = -1  # marker: do not read this body
                            else:
                                skip = pos - parsed[0]
                                span_end = min(span_end, parsed[1])
                                if parsed[2] is not None and parsed[2] != source.size:
                                    # The source's real size wins over the
                                    # stale one from before the refresh.
                                    source = _dc_replace(source, size=parsed[2])
                        if skip < 0:
                            pass  # refresh noted above; body unread, context exits
                        elif skip:
                            log.info("YouTube answered %s to a Range request; skipping %d bytes",
                                     resp.status_code, skip)
                        if skip >= 0:
                            async for chunk in resp.aiter_bytes(CHUNK):
                                if skip:
                                    if len(chunk) <= skip:
                                        skip -= len(chunk)
                                        continue
                                    chunk = chunk[skip:]
                                    skip = 0
                                remaining = span_end - pos + 1
                                if remaining <= 0:
                                    break  # span already filled; don't consume more
                                chunk = chunk[:remaining]  # never send more than asked for
                                if chunk:
                                    yield chunk
                                    pos += len(chunk)
                                    credit = len(chunk) / PROGRESS_PER_RETRY
                                    error_budget = min(float(MAX_RETRIES), error_budget + credit)
                                    refresh_budget = min(float(MAX_RETRIES), refresh_budget + credit)
                                    if refresh_budget >= MAX_RETRIES:
                                        refreshed = 0  # link healthy again
                                    METRICS.stream_bytes.inc(len(chunk))
                                    if pos > span_end:
                                        # Span filled (e.g. a 200 body that
                                        # ignored Range): stop reading instead
                                        # of downloading/discarding the rest
                                        # of the file while the Echo waits.
                                        break
            except httpx.TransportError as exc:
                # A network blip: carry on from the exact byte we reached.
                if error_budget < 1:
                    log.warning("giving up on the stream at byte %d: %r", pos, exc)
                    return
                error_budget -= 1
                await asyncio.sleep(RETRY_EVERY * max(1, int(MAX_RETRIES - error_budget)))
                continue
            if refresh is not None:
                # Outside the connection context now: sleep, re-resolve, probe.
                status, delay = refresh
                refreshed += 1
                refresh_budget -= 1
                await asyncio.sleep(delay)
                log.info("YouTube answered %s mid-song for %s; refreshing link",
                         status, video_id or "?")
                if video_id:
                    try:
                        self._resolver.invalidate(video_id)
                        new_source = await self._resolver.get(video_id)
                        if new_source.size is None:
                            new_source = await self._learn_size(video_id, new_source)
                        else:
                            # Same stale-size trap as open(): adopt the
                            # probe's real total so spans clamp to the
                            # file the refreshed link actually serves.
                            _resp = await self._wait_until_ready(video_id, new_source)
                            new_source = self._adopt_probe_size(
                                video_id, new_source, _resp)
                        if new_source.size != source.size:
                            # Different format/size than the link we
                            # started with: adopt the new size; the loop
                            # clamps spans to it (and stops if we're
                            # already past its end).
                            log.info("refreshed source for %s size %s -> %s",
                                     video_id, source.size, new_source.size)
                        source = new_source
                    except Exception as exc:  # the refresh failed (StreamError, ...)
                        log.warning("could not refresh the link for %s: %s", video_id, exc)
                        return
                continue
            if pos <= span_end:  # upstream ended early (incl. a short 200 body
                # that never reached the skip point): retry from the same byte,
                # bounded by the same proportional budget as network blips.
                if error_budget < 1:
                    log.warning("YouTube closed the stream early at byte %d", pos)
                    return
                error_budget -= 1
                log.info("YouTube closed early at byte %d; retrying (budget %.2f)",
                         pos, error_budget)
                await asyncio.sleep(RETRY_EVERY * max(1, int(MAX_RETRIES - error_budget)))
                continue

    async def _probe(self, source: AudioSource) -> httpx.Response:
        headers = {**source.headers, "Range": "bytes=0-0"}
        try:
            async with self._probe_client.stream("GET", source.url, headers=headers) as resp:
                return resp  # body (1 byte) is discarded when the context closes
        except httpx.TransportError as exc:
            # A network problem, not a bug: one log line (by the caller), not a traceback.
            raise StreamError(502, f"could not reach YouTube ({type(exc).__name__})") from exc

    async def _wait_until_ready(
        self, video_id: str, source: AudioSource
    ) -> httpx.Response:
        # Retry budget: a fresh link may 403 during warmup, and 429/5xx (or a
        # transport blip) is transient at open/refresh time too, not just
        # mid-body. An old cached link still gets a short budget (3 s) so a
        # transient refusal doesn't kill the song instantly.
        deadline = max(source.resolved_at + WARMUP_SECONDS, time.monotonic() + 3.0)
        while True:
            try:
                resp = await self._probe(source)
            except StreamError:
                if time.monotonic() >= deadline:
                    self._resolver.invalidate(video_id)
                    raise
                await asyncio.sleep(RETRY_EVERY)
                continue
            if resp.status_code in (200, 206):
                if resp.status_code == 206:
                    # The probe asked for bytes=0-0: a 206 whose
                    # Content-Range doesn't start at 0 (or is malformed)
                    # is not proof this link serves the file we think.
                    parsed = _parse_content_range(resp.headers.get("content-range"))
                    if parsed is None or parsed[0] != 0:
                        if time.monotonic() >= deadline:
                            self._resolver.invalidate(video_id)
                            raise StreamError(
                                502, "YouTube answered 206 with bad Content-Range",
                                upstream_status=206)
                        await asyncio.sleep(RETRY_EVERY)
                        continue
                return resp
            # 410 is a dead link, and a 403 on a link past its warmup window
            # is an expired one: retrying the same URL won't revive either.
            # Raise with the upstream status so open() can re-resolve once.
            dead = resp.status_code == 410 or (
                resp.status_code == 403
                and time.monotonic() > source.resolved_at + WARMUP_SECONDS
            )
            retryable = resp.status_code in (403, 429) or resp.status_code >= 500
            if dead or not retryable or time.monotonic() >= deadline:
                self._resolver.invalidate(video_id)
                raise StreamError(
                    502,
                    f"YouTube refused the audio ({resp.status_code})",
                    upstream_status=resp.status_code,
                )
            delay = RETRY_EVERY
            if resp.status_code == 429:
                delay = _retry_after(resp.headers.get("retry-after"), delay, cap=2.0)
            await asyncio.sleep(min(delay, max(0.0, deadline - time.monotonic())))

    @staticmethod
    def _adopt_probe_size(video_id: str, source: AudioSource,
                          resp: httpx.Response) -> AudioSource:
        """Source with the probe response's real size, if it reported one."""
        real = _header_size(resp.headers)
        if real is not None and real != source.size:
            log.info("source size for %s corrected %s -> %s (probe)",
                     video_id, source.size, real)
            return _dc_replace(source, size=real)
        return source

    async def _learn_size(self, video_id: str, source: AudioSource) -> AudioSource:
        # One probe only: _wait_until_ready already proved the link and
        # its response carries the size. A second probe here could fail
        # transiently (429/5xx/blip) and kill a song whose link was fine.
        resp = await self._wait_until_ready(video_id, source)
        size = _header_size(resp.headers)
        if size is None:
            raise StreamError(502, "YouTube did not report the file size")
        return AudioSource(
            url=source.url,
            headers=source.headers,
            size=size,
            mime=source.mime,
            expires=source.expires,
            resolved_at=source.resolved_at,
        )
