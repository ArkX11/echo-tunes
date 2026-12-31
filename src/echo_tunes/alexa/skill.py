"""The Alexa skill: turns voice intents and playback events into AudioPlayer responses."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import weakref
import difflib
import json
import os
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from echo_tunes import tokens
from echo_tunes.alexa import responses as r
from echo_tunes.cache import BoundedTTLCache
from echo_tunes.history import History
from echo_tunes.metrics import METRICS
from echo_tunes.music.catalog import Catalog, Collection, NotSignedIn, SignInRejected, Track
from echo_tunes.music.resolver import AudioResolver
from echo_tunes.player.state import PlayerState
from echo_tunes.player.store import StateStore

log = logging.getLogger(__name__)


def _offset_ms(value: Any, fallback: int = 0) -> int:
    """offsetInMilliseconds from Alexa: 0 is a real position (song just
    restarted), not "missing" -- ``value or fallback`` kept the old
    position and resume jumped back to it."""
    if value is None:
        return max(0, fallback)
    try:
        return max(0, int(value))
    except Exception:
        return max(0, fallback)

MAX_FAILURES_IN_A_ROW = 3
# Alexa waits ~8 s for an answer; a playlist or mix takes up to two YouTube Music calls.
COLLECTION_BUDGET = 7.0
UNDO_SECONDS = 15 * 60  # how long "Undo" after "Play + radio" keeps the old queue
UNDO_DEVICES = 32  # Echos whose old queue is kept for undo at once

HELP = (
    "Aqui é o meu som. Você pode dizer: tocar, seguido de uma música ou artista. "
    "Ou: tocar rádio de, seguido de uma música. Para buscar no YouTube inteiro, "
    "acrescente: no YouTube. Se você entrou na sua conta, diga: tocar minhas "
    "curtidas, ou tocar minha playlist, seguido do nome dela. Com a música "
    "tocando, diga próxima, anterior, pausar, aleatório, ou pergunte o que está "
    "tocando. Para parar e limpar a fila, diga: peça para meu som limpar. "
    "Depois de escolher uma música no painel, diga: peça para meu som continuar."
)
SIGN_IN_REJECTED = (
    "O YouTube Music não está aceitando seu login agora, então suas músicas "
    "pessoais não estão disponíveis. As outras músicas continuam tocando."
)
SIGN_IN_FIRST = (
    "Para tocar suas músicas pessoais, primeiro entre na sua conta do YouTube Music."
)


@dataclass(frozen=True, slots=True)
class SkillConfig:
    base_url: str
    stream_secret: bytes
    stream_ttl_seconds: int
    radio_length: int
    max_queue: int


class Skill:
    def __init__(
        self,
        cfg: SkillConfig,
        catalog: Catalog,
        resolver: AudioResolver,
        store: StateStore,
        history: History | None = None,
    ) -> None:
        self.cfg = cfg
        self.history = history
        self.catalog = catalog
        self.resolver = resolver
        self.store = store
        # One lock per Echo so its events are handled in order. Weak values: a lock disappears
        # as soon as nothing is waiting on it, so this never grows.
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._background: set[asyncio.Task[None]] = set()
        # "Undo" after "Play + radio" on the web: the songs that were up next, per Echo.
        self._undo: BoundedTTLCache[str, _Undo] = BoundedTTLCache(UNDO_DEVICES, UNDO_SECONDS)
        # Newest user request per Echo. Ask/direct-play searches run outside
        # the device lock, so a slow older request must not dispatch over a
        # newer one (or over a pause/clear that landed meanwhile).
        self._gen: dict[str, int] = {}
        self._gen_counter = 0  # global: pruned devices never reuse a number

    # --- entry point ------------------------------------------------------------------------
    def _bump_gen(self, device: str) -> int:
        # Monotonic across devices: if this device's entry was pruned, a
        # stale pending request holding its old number must not match the
        # new one by recycling (old gen=1 vs new gen=1).
        self._gen_counter = max(self._gen_counter,
                                max(self._gen.values(), default=0)) + 1
        gen = self._gen_counter
        self._gen[device] = gen
        if len(self._gen) > 64:  # device ids are unbounded; keep newest entries
            for old in list(self._gen)[:-64]:
                del self._gen[old]
        return gen

    def _gen_current(self, device: str, gen: int | None) -> bool:
        return gen is None or self._gen.get(device, 0) == gen

    async def _acquire(self, device: str, deadline: float | None) -> asyncio.Lock:
        """Device lock, waiting only until ``deadline`` (monotonic).

        Cancelling Lock.acquire() can eat a wakeup, so the acquire runs as
        its own task: on timeout it releases the lock whenever it lands.
        """
        lock = self._lock_for(device)
        if deadline is not None and deadline - time.monotonic() <= 0:
            raise TimeoutError
        task = asyncio.ensure_future(lock.acquire())

        def _release_late(t: asyncio.Task) -> None:
            if not t.cancelled() and t.exception() is None:
                lock.release()

        try:
            if deadline is None:
                await asyncio.shield(task)
            else:
                done, _ = await asyncio.wait(
                    {task}, timeout=max(0.0, deadline - time.monotonic()))
                if task not in done:
                    task.add_done_callback(_release_late)
                    raise TimeoutError
        except asyncio.CancelledError:
            # Caller cancelled while waiting: the acquire task lives on
            # and would hold the lock forever with nobody to release it.
            if task.done():
                _release_late(task)
            else:
                task.add_done_callback(_release_late)
            raise
        task.result()
        return lock

    async def handle(self, envelope: dict[str, Any]) -> r.Response:
        request = envelope.get("request") or {}
        kind = str(request.get("type", ""))
        device = _device_id(envelope)
        if kind.startswith("PlaybackController.") or kind == "LaunchRequest":
            # A fresh command/conversation beats a pending ask: it must not
            # dispatch over the launch greeting either.
            self._bump_gen(device)
        if kind == "IntentRequest":
            intent0 = request.get("intent") or {}
            name0 = str(intent0.get("name", ""))
            # AskIntent with a query and the direct play intents search
            # outside the device lock (AI/search take seconds; holding it
            # stalls pause/next/nearly-finished). They re-acquire the lock
            # only to mutate state, bounded by their deadline, and only if
            # still the newest request. Nothing is saved here: the dispatch
            # re-reads and saves the fresh state (saving a copy captured
            # before the ask reverted the queue the ask had just replaced).
            if name0 == "AskIntent" and not _slot(intent0, "query").strip():
                # Empty ask re-opens the question: newest turn wins, a
                # pending older ask must not dispatch over it.
                self._bump_gen(device)
            if name0 == "LikeIntent":
                # Like is a network call: run it outside the device lock
                # (pause/next/nearly-finished must not wait behind it) and
                # do not save the snapshot over fresher state.
                try:
                    return await self._like_timed(self.store.get(device), envelope)
                except TimeoutError:
                    return r.build("Desculpa, o YouTube Music está lento agora.")
            if name0 == "AskIntent" and _slot(intent0, "query").strip():
                gen = self._bump_gen(device)
                return await self._ask(_slot(intent0, "query"), self.store.get(device),
                                       device, gen=gen)
            if name0 in ("PlayIntent", "PlayRadioIntent", "SongNameIntent",
                         "PlayYouTubeIntent", "PlayLikedIntent",
                         "PlayPlaylistIntent", "PlayMixIntent"):
                # An empty direct intent only asks a clarifying question;
                # it is not a new command and must not cancel a pending ask.
                _empty_direct = (
                    (name0 in ("PlayIntent", "PlayRadioIntent", "SongNameIntent",
                               "PlayYouTubeIntent")
                     and not _youtube_query(
                         _slot(intent0, "query") or _slot(intent0, "song"))[0])
                    or (name0 == "PlayPlaylistIntent"
                        and not _slot(intent0, "playlist")))
                if not _empty_direct:
                    gen = self._bump_gen(device)
                    try:
                        return await self._intent(
                            request, envelope, self.store.get(device),
                            device, gen=gen, deadline=time.monotonic() + 7.0)
                    except TimeoutError:
                        # Never a 500 to Alexa; and a superseded request
                        # stays silent instead of speaking over the newer one.
                        if not self._gen_current(device, gen):
                            return r.empty()
                        log.warning("direct intent timed out: %s", name0)
                        return r.build("Desculpa, demorou demais. Tenta de novo.")
            if name0 in ("AMAZON.PauseIntent", "AMAZON.StopIntent",
                         "AMAZON.CancelIntent", "ClearQueueIntent",
                         "AMAZON.NextIntent", "AMAZON.PreviousIntent",
                         "AMAZON.ResumeIntent", "AMAZON.ShuffleOnIntent",
                         "AMAZON.ShuffleOffIntent", "AMAZON.LoopOnIntent",
                         "AMAZON.LoopOffIntent", "AMAZON.RepeatIntent",
                         "AMAZON.StartOverIntent", "AMAZON.HelpIntent",
                         "AMAZON.FallbackIntent"):
                # Newest command wins: a pending ask must not play over it.
                self._bump_gen(device)
        async with self._lock_for(device):
            state = self.store.get(device)
            try:
                response = await self._dispatch(kind, request, envelope, state, device)
            finally:
                self.store.put(device, state)
        return response

    async def _dispatch(
        self,
        kind: str,
        request: dict[str, Any],
        envelope: dict[str, Any],
        state: PlayerState,
        device: str,
    ) -> r.Response:
        if kind == "LaunchRequest":
            return _elicit(
                "Meu som aberto. O que você quer ouvir?",
                reprompt="Diga uma música, um artista ou o nome de uma playlist.",
            )
        if kind == "IntentRequest":
            return await self._intent(request, envelope, state, device)
        if kind.startswith("AudioPlayer."):
            return await self._audio_event(
                kind.removeprefix("AudioPlayer."), request, state, device
            )
        if kind.startswith("PlaybackController."):
            return await self._button(kind.removeprefix("PlaybackController."), envelope, state)
        if kind == "System.ExceptionEncountered":
            log.warning("Alexa reported an error: %s", (request.get("error") or {}).get("message"))
            return r.empty()
        if kind == "SessionEndedRequest":
            return r.empty()
        log.info("ignoring request type %s", kind)
        return r.empty()

    # --- voice intents ------------------------------------------------------------------------
    async def _intent(
        self, request: dict[str, Any], envelope: dict[str, Any], state: PlayerState, device: str,
        *, gen: int | None = None, deadline: float | None = None,
    ) -> r.Response:
        intent = request.get("intent") or {}
        name = str(intent.get("name", ""))
        query = _slot(intent, "query")
        METRICS.intent(name)
        log.info("intent %s dialog=%s query=%r playlist=%r", name, request.get("dialogState"), query, _slot(intent, "playlist"))
        if name == "AskIntent":
            return await self._ask(query, state, device)
        if name in ("AMAZON.PauseIntent", "AMAZON.StopIntent",
                    "AMAZON.CancelIntent", "ClearQueueIntent",
                    "AMAZON.NextIntent", "AMAZON.PreviousIntent",
                    "AMAZON.ResumeIntent", "AMAZON.StartOverIntent",
                    "AMAZON.RepeatIntent", "AMAZON.ShuffleOnIntent",
                    "AMAZON.ShuffleOffIntent", "AMAZON.LoopOnIntent",
                    "AMAZON.LoopOffIntent"):
            # Sync local state with what the Echo says is really playing
            # (token/activity/offset) before acting on state.current.
            _ap = ((envelope.get("context") or {}).get("AudioPlayer") or {})
            _idx = state.index_from_token(_ap.get("token"))
            if _idx is not None:
                state.index = _idx
                try:
                    state.offset_ms = _offset_ms(
                        _ap.get("offsetInMilliseconds"), state.offset_ms)
                except Exception:
                    pass
                state.position_ms = state.offset_ms
                _act = str(_ap.get("playerActivity") or "")
                if _act:
                    state.playing = _act == "PLAYING"
                    if _act in ("PLAYING", "PAUSED"):
                        state.finished = False
                state.since = time.time()

        match name:
            case "PlayIntent" | "PlayRadioIntent" | "SongNameIntent" | "PlayYouTubeIntent":
                query, on_youtube = _youtube_query(query or _slot(intent, "song"))
                if not query:
                    return _elicit(
                        "O que você quer ouvir?",
                        reprompt="Diga uma música ou um artista.",
                    )
                return await self._start(
                    query,
                    state,
                    device,
                    radio_intro=name == "PlayRadioIntent",
                    youtube=on_youtube or name == "PlayYouTubeIntent",
                    gen=gen, deadline=deadline,
                )
            case "PlayLikedIntent" | "PlayPlaylistIntent" | "PlayMixIntent":
                return await self._start_collection(name, intent, state,
                                                    device=device, gen=gen,
                                                    deadline=deadline)
            case "LikeIntent":
                try:
                    return await self._like_timed(state, envelope)
                except TimeoutError:
                    return r.build("Desculpa, o YouTube Music está lento agora.")
            case "WhatsPlayingIntent":
                return r.build(self._whats_playing(envelope, state))
            case "AMAZON.PauseIntent":
                _cand = self._reject_candidate(envelope, state)
                _resp = r.build(directives=[r.stop()])
                self._mark_stopped(envelope, state)
                self._do_reject(_cand)  # only after the stop is certain
                return _resp
            case "AMAZON.CancelIntent":
                # "Never mind" is not a rejection of the song.
                self._mark_stopped(envelope, state)
                return r.build(directives=[r.stop()])
            case "AMAZON.StopIntent" if _answering(envelope):
                # "Stop" in reply to a question ends the conversation AND the audio:
                # the session may be open while music is playing (chat kept it open).
                self._mark_stopped(envelope, state)
                return r.build(directives=[r.stop()])
            case "AMAZON.StopIntent" | "ClearQueueIntent":
                # A bare "Alexa, stop" arrives as PauseIntent while music plays (Alexa's rule),
                # so these come from "Alexa, ask my tunes to stop / clear".
                return self._clear(envelope, state, device)
            case "AMAZON.ResumeIntent":
                return self._resume(envelope, state, speak=True)
            case "AMAZON.NextIntent":
                _cand = self._reject_candidate(envelope, state)
                _resp = await self._skip(state, forward=True, speak=True)
                # Reject only if the skip actually landed on a next song:
                # end-of-queue must not teach "that search was wrong".
                _dirs = ((_resp.get("response") or {}).get("directives") or [])
                if any(isinstance(d, dict) and d.get("type") == "AudioPlayer.Play"
                       for d in _dirs):
                    self._do_reject(_cand)
                return _resp
            case "AMAZON.PreviousIntent":
                return await self._skip(state, forward=False, speak=True)
            case "AMAZON.StartOverIntent" | "AMAZON.RepeatIntent":
                if not state.current:
                    return r.build("Não está tocando nada.")
                return r.build(directives=[self._play(state, state.index)])
            case "AMAZON.ShuffleOnIntent" | "AMAZON.ShuffleOffIntent":
                on = name == "AMAZON.ShuffleOnIntent"
                state.set_shuffle(on)
                return r.build(
                    f"Aleatório {'ativado' if on else 'desativado'}.",
                    directives=await self._requeue_next_timed(state),
                )
            case "AMAZON.LoopOnIntent" | "AMAZON.LoopOffIntent":
                state.loop = name == "AMAZON.LoopOnIntent"
                return r.build(
                    f"Loop {'ativado' if state.loop else 'desativado'}.",
                    directives=await self._requeue_next_timed(state),
                )
            case "AMAZON.HelpIntent":
                return _elicit(HELP, reprompt="O que você quer ouvir?")
            case "AMAZON.FallbackIntent":
                return _elicit(
                    "Desculpa, não entendi. Diga uma música, um artista ou "
                    "o nome de uma playlist.",
                    reprompt="O que você quer ouvir?",
                )
            case _:
                return r.build()


    def _reject_candidate(self, envelope: dict[str, Any],
                          state: PlayerState) -> str | None:
        """Video id to reject IF the pause/skip then succeeds, else None.

        Paused/skipped within 15s of a searched song: probably the wrong
        one. Marking happens in _do_reject, after the command lands, so a
        failed/end-of-queue skip teaches nothing.
        """
        try:
            _ap = ((envelope.get("context") or {}).get("AudioPlayer") or {})
            offset = int(_ap.get("offsetInMilliseconds") or 0)
            _tok = _ap.get("token")
            if _tok and state.index_from_token(_tok) != state.index:
                return None  # offset is from another track
            if state.current and 0 < offset < 15000:
                return state.current.video_id
        except Exception as _e:
            log.warning("reject candidate failed: %s", type(_e).__name__)
        return None

    def _do_reject(self, video_id: str | None) -> None:
        if not video_id:
            return
        try:
            self.catalog.reject_last(video_id)
        except Exception as _e:
            log.warning("reject failed: %s", type(_e).__name__)

    @staticmethod
    def _real_current(envelope: dict[str, Any] | None,
                      state: PlayerState) -> tuple[Any, bool, int, bool]:
        """(track, playing, offset_ms, known) from Alexa's own context.

        The envelope's AudioPlayer token/activity is what the Echo is
        really doing; state.current can be stale (dashboard pick, event
        not yet delivered). known=False: something outside our queue is
        playing and we cannot name/like it.
        """
        _ap = ((envelope or {}).get("context") or {}).get("AudioPlayer") or {}
        _tok, _act = _ap.get("token"), str(_ap.get("playerActivity") or "")
        try:
            offset = max(0, int(_ap.get("offsetInMilliseconds") or 0))
        except Exception:
            offset = state.offset_ms
        if _tok:
            idx = state.index_from_token(_tok)
            if idx is None:
                return None, _act == "PLAYING", offset, False
            playing = _act == "PLAYING" if _act else bool(
                state.playing and idx == state.index and not state.finished)
            return state.tracks[idx], playing, offset, True
        cur = state.current
        return cur, bool(cur and state.playing and not state.finished), \
            state.offset_ms, True

    def _whats_playing(self, envelope: dict[str, Any],
                       state: PlayerState) -> str:
        track, playing, _off, known = self._real_current(envelope, state)
        if not known:
            return ("Está tocando algo fora da fila do meu som, "
                    "não consegui identificar.")
        if track is None:
            return "Não está tocando nada."
        if playing:
            return f"Está tocando {track.spoken}."
        if state.finished and state.current is track:
            return f"A última música foi {track.spoken}."
        return f"Está pausado em {track.spoken}."

    @staticmethod
    def _mark_stopped(envelope: dict[str, Any] | None,
                      state: PlayerState) -> None:
        """Local state after we tell the Echo to stop (event comes later)."""
        _ap = ((envelope or {}).get("context") or {}).get("AudioPlayer") or {}
        if state.index_from_token(_ap.get("token")) == state.index:
            try:
                state.offset_ms = _offset_ms(
                    _ap.get("offsetInMilliseconds"), state.offset_ms)
            except Exception:
                pass
        state.playing = False
        state.position_ms = state.offset_ms
        state.since = time.time()

    async def _ask(self, query: str, state: PlayerState, device: str,
                   *, gen: int | None = None) -> r.Response:
        """Free-text entry: Alexa only transcribes; the server (AI + fuzzy) decides."""
        if not query.strip():
            return r.build(directives=[{
                "type": "Dialog.Delegate",
                "updatedIntent": {"name": "AskIntent", "confirmationStatus": "NONE",
                                  "slots": {"query": {"name": "query", "confirmationStatus": "NONE"}}},
            }], end_session=False)
        text = query.strip()
        if gen is None:
            gen = self._bump_gen(device)
        # Single ~7 s deadline for the whole ask (Alexa allows ~8 s):
        # library, AI and dispatch share it instead of each having its
        # own budget that could sum past the deadline.
        _deadline = time.monotonic() + 7.0
        def _left(reserve: float = 0.0) -> float:
            # No floor: a minimum here would silently break the 7 s cap.
            return _deadline - time.monotonic() - reserve
        if _whats_playing_ask(text):
            # "Que musica e essa?" is about the current track, not a
            # search: answer from state, no AI/library/search (the AI
            # prompt does not even receive the current track, and the
            # chat gate used to turn this into a queue-replacing search).
            try:
                _fresh = self.store.get(device)
            except Exception:
                _fresh = state
            _answer = self._whats_playing({}, _fresh)
            log.info("ask %r -> whats-playing %r", text, _answer)
            return _elicit(_answer, reprompt="Pode falar.")
        titles: list[str] = []
        try:
            if _left(4.0) > 0:
                titles = [i.title for i in await asyncio.wait_for(
                    self.catalog.library_playlists(), min(1.5, _left(4.0)))]
        except Exception as _le:
            log.warning("library_playlists failed: %s", type(_le).__name__)
        _all_hist = getattr(self, "_chat_history", None)
        if not isinstance(_all_hist, dict):
            _all_hist = self._chat_history = {}
        _now_ts = time.time()
        # Prune expired devices and cap the map (device ids are unbounded).
        for _dev in list(_all_hist):
            _all_hist[_dev][:] = [h for h in _all_hist[_dev] if _now_ts - h[0] < 600]
            if not _all_hist[_dev] and _dev != device:
                del _all_hist[_dev]
        while len(_all_hist) >= 32 and device not in _all_hist:
            _all_hist.pop(next(iter(_all_hist)))
        _hist = _all_hist.setdefault(device, [])
        def _record() -> None:
            # History only after the dispatch actually succeeded, so a
            # failed/timed-out ask does not contaminate the next turn.
            _hist.append((time.time(), text, decision))
            del _hist[:-3]
        _complained = state.current.video_id if state.current else None
        _kind = _complaint_kind(text)
        if _kind:
            # "nao gostei/pula essa" is a command, not a search or a
            # chat: skip/stop the current song, no AI call needed. Only
            # dislike (or a very quick skip) teaches rejection; a neutral
            # "proxima musica" after a minute must not ban the right
            # song from that search for 6 h.
            decision = ("skip", "")
            log.info("ask %r -> %r (complaint %s)", text, decision, _kind)
            return await self._complaint(
                device, gen, _deadline, _record, _complained,
                reject=_kind == "reject" or _quick_skip(state))
        try:
            # Reserve ~2 s of the shared deadline for the dispatch.
            _ai_deadline = min(time.monotonic() + 4.5, _deadline - 2.0)
            if _ai_deadline - time.monotonic() <= 0.05:
                raise TimeoutError
            decision = await asyncio.wait_for(
                asyncio.to_thread(_ai_decide, text, titles,
                                  [(h[1], h[2]) for h in _hist],
                                  deadline=_ai_deadline),
                max(0.05, _ai_deadline - time.monotonic()) + 0.2)
        except TimeoutError:
            log.warning("ask ai timed out: %r", text)
            decision = None
        if decision is None:
            decision = _fuzzy_decide(text, titles)
        log.info("ask %r -> %r", text, decision)
        action, value = decision
        if not self._gen_current(device, gen):
            log.info("ask superseded, not dispatching: %r", text)
            return r.empty()
        if action == "skip":
            return await self._complaint(
                device, gen, _deadline, _record, _complained,
                reject=_complaint_kind(text) == "reject" or _quick_skip(state))
        if action == "chat" and value:
            _record()
            return r.build(value, reprompt="Pode falar.", directives=[{
                "type": "Dialog.ElicitSlot", "slotToElicit": "query",
                "updatedIntent": {"name": "AskIntent", "confirmationStatus": "NONE",
                                  "slots": {"query": {"name": "query", "confirmationStatus": "NONE"}}},
            }], end_session=False)
        if _left() <= 0:
            return r.build("Desculpa, demorou demais. Tenta de novo.")
        # Search runs outside the device lock; _start/_start_collection
        # acquire it (bounded by the shared deadline) only to mutate
        # state, and only if this ask is still the newest request.
        try:
            if action == "playlist" and value:
                _resp = await self._start_collection(
                    "PlayPlaylistIntent",
                    {"slots": {"playlist": {"value": value}}}, state,
                    device=device, gen=gen, deadline=_deadline)
            elif action == "liked":
                _resp = await self._start_collection(
                    "PlayLikedIntent", {"slots": {}}, state,
                    device=device, gen=gen, deadline=_deadline)
            else:
                # "no YouTube" no texto livre (HELP promete): busca no
                # YouTube inteiro, sem o sufixo na query. Vale se a IA
                # manteve o sufixo no value ou so no texto falado.
                _q, _yt = _youtube_query(value or text)
                if not _yt:
                    _q2, _yt = _youtube_query(text)
                    if _yt and _q2:
                        # value da IA ja limpo vence; so usa o texto
                        # limpo se o value era o sufixo sozinho.
                        _q = _q or _q2
                _resp = await self._start(
                    _q or value or text, state, device,
                    radio_intro=action == "radio", youtube=_yt,
                    gen=gen, deadline=_deadline)
        except TimeoutError:
            if not self._gen_current(device, gen):
                return r.empty()
            log.warning("ask dispatch timed out: %r", text)
            return r.build("Desculpa, demorou demais. Tenta de novo.")
        # History only if it actually played (AudioPlayer.Play directive);
        # "couldn't find"/sign-in/empty answers do not count as a turn.
        _dirs = ((_resp.get("response") or {}).get("directives") or [])
        if any(isinstance(d, dict) and d.get("type") == "AudioPlayer.Play" for d in _dirs):
            _record()
        return _resp

    async def _complaint(self, device: str, gen: int, deadline: float,
                         record: Any, complained: str | None = None,
                         reject: bool = True) -> r.Response:
        """Complaint about the current song: reject it and skip (or stop).

        Only the track that was current when the user complained may be
        skipped, and only while it is actually playing. If it changed
        meanwhile, the new track is innocent: do nothing to it. If it is
        paused/finished, just remove/stop it -- skipping would start
        playing something the user never asked for. Radio top-up runs
        outside the device lock, inside the ask deadline, and loop is
        preserved (a complaint is not a loop-off command).
        """
        more: list = []
        attempted = False
        rejected = False
        while True:
            try:
                lock = await self._acquire(device, deadline)
            except TimeoutError:
                if not self._gen_current(device, gen):
                    return r.empty()
                return r.build("Desculpa, demorou demais. Tenta de novo.")
            try:
                if not self._gen_current(device, gen):
                    return r.empty()
                state = self.store.get(device)
                cur = state.current
                if cur is None or complained is None or cur.video_id != complained:
                    return r.build("Entendi.")
                def _reject_now() -> None:
                    nonlocal rejected
                    if reject and not rejected:
                        rejected = True
                        self._do_reject(cur.video_id)
                if not state.playing or state.finished:
                    # Paused/finished: remove and stop, never skip-start.
                    del state.tracks[state.index]
                    if state.enqueued == complained:
                        state.enqueued = ""
                    if state.pending == complained:
                        state.pending = ""
                    state.unshuffled = [v for v in state.unshuffled
                                        if v != complained]
                    state.index = min(state.index, max(0, len(state.tracks) - 1))
                    state.playing = False
                    state.finished = False
                    state.offset_ms = 0
                    state.position_ms = 0
                    state.since = time.time()
                    _reject_now()  # removal is certain now
                    self.store.put(device, state)
                    record()
                    return r.build("Entendi, tirei essa.", directives=[r.stop()])
                if more:
                    state.extend(more, self.cfg.max_queue)
                    more = []
                idx = state.index + 1 if state.index + 1 < len(state.tracks) else None
                if idx is not None:
                    _resp = r.build(directives=[self._play(state, idx)])
                    _reject_now()  # skip landed
                    self.store.put(device, state)
                    record()
                    return _resp
                # Last track: needs radio. Fetch it outside the lock with
                # whatever is left of the deadline (reserve for dispatch);
                # with no time left, stop the complained track instead of
                # speaking "demorou" while it keeps playing.
                _left = deadline - time.monotonic() - 0.3
                if attempted or _left <= 0.05:
                    state.playing = False
                    state.finished = False
                    state.position_ms = state.offset_ms
                    state.since = time.time()
                    _reject_now()  # stop is certain now
                    self.store.put(device, state)
                    record()
                    return r.build("Entendi, parei essa.", directives=[r.stop()])
                seed = cur.video_id
            finally:
                lock.release()
            attempted = True
            try:
                more = await asyncio.wait_for(
                    self.catalog.radio(seed, self.cfg.radio_length),
                    min(3.0, _left))
            except Exception as _e:
                log.warning("complaint top_up failed: %s", type(_e).__name__)
                more = []

    async def _start(
        self, query: str, state: PlayerState, device: str, *, radio_intro: bool, youtube: bool,
        gen: int | None = None, deadline: float | None = None,
    ) -> r.Response:
        # Search outside the device lock; with gen set, state is re-read
        # under the lock (bounded by deadline) and only mutated if this
        # is still the newest request for the Echo.
        service = "YouTube" if youtube else "YouTube Music"
        _budget = 3.0 if deadline is None else min(3.0, deadline - time.monotonic())
        if _budget <= 0:
            raise TimeoutError
        try:
            if youtube:
                track = await asyncio.wait_for(self.catalog.search_video(query), _budget)
            else:
                track = await asyncio.wait_for(self.catalog.search_song(query), _budget)
        except TimeoutError:
            if deadline is not None and time.monotonic() >= deadline:
                raise
            if not self._gen_current(device, gen):
                return r.empty()
            log.warning("%s search timed out", service)
            METRICS.youtube_errors.inc()
            return r.build(f"Desculpa, não consegui falar com o {service}. Tenta de novo.")
        except Exception as exc:
            if not self._gen_current(device, gen):
                return r.empty()
            # Only the error's type: yt-dlp's messages can carry YouTube URLs.
            log.warning("%s search failed: %s", service, type(exc).__name__)
            METRICS.youtube_errors.inc()
            return r.build(f"Desculpa, não consegui falar com o {service}. Tenta de novo.")
        if not self._gen_current(device, gen):
            log.info("start superseded, not playing: %r", query)
            return r.empty()
        if track is None:
            where = " no YouTube" if youtube else ""
            return r.build(f"Desculpa, não encontrei {query}{where}.")
        self.resolver.warm(track.video_id)  # start fetching the audio link right away
        lock = await self._acquire(device, deadline) if gen is not None else None
        try:
            if gen is not None:
                if not self._gen_current(device, gen):
                    log.info("start superseded at dispatch: %r", query)
                    return r.empty()
                state = self.store.get(device)
            state.loop = False  # pedido novo deu certo: desliga o loop (Arthur, 2026-12-29)
            state.replace([track], self.cfg.max_queue)
            state.failures = 0
            label = "Rádio de" if radio_intro else "No YouTube:" if youtube else "Pedido"
            state.source = f'{label} "{query}"'
            state.source_kind = "radio" if radio_intro else "ask"
            # Answer Alexa now (it allows ~8 s); the radio that follows is fetched afterwards.
            self._in_background(self._fill_radio(device, state.rev, track))
            if radio_intro:
                _speech = f"Começando uma rádio baseada em {track.spoken}."
            elif youtube:
                _speech = f"Tocando {track.spoken}, do YouTube."
            else:
                _speech = f"Tocando {track.spoken}."
            _resp = r.build(_speech, directives=[self._play(state, 0)])
            if gen is not None:
                self.store.put(device, state)
            return _resp
        finally:
            if lock is not None:
                lock.release()

    async def _fill_radio(
        self, device: str, rev: int, seed: Track, *, seed_last: bool = False
    ) -> None:
        """Add radio after ``seed``, unless the queue was replaced meanwhile (or, with
        ``seed_last``, the seed is no longer the last song: another pick came after it)."""
        try:
            radio = await self.catalog.radio(seed.video_id, self.cfg.radio_length)
        except Exception as exc:
            log.warning("radio for %s failed: %s", seed.video_id, exc)
            return
        async with self._lock_for(device):
            state = self.store.get(device)
            if state.rev != rev:  # something else was asked for meanwhile
                return
            if seed_last and (not state.tracks or state.tracks[-1].video_id != seed.video_id):
                return
            # The picks before the radio stay in place even with shuffle on.
            state.extend(radio, self.cfg.max_queue, keep_through=seed.video_id)
            self.store.put(device, state)
            self._warm_next(state)

    def _lock_for(self, device: str) -> asyncio.Lock:
        lock = self._locks.get(device)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[device] = lock
        return lock

    async def wait_background(self) -> None:
        """Wait for background work (tests use this)."""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    async def _start_collection(
        self, name: str, intent: dict[str, Any], state: PlayerState,
        *, device: str = "unknown", gen: int | None = None,
        deadline: float | None = None,
    ) -> r.Response:
        """Play liked songs, a playlist or a mix from the signed-in account."""
        wanted = _slot(intent, "playlist") or _slot(intent, "mix", resolved=True)
        if name == "PlayPlaylistIntent" and not wanted:
            # AskIntent/query, nao PlayPlaylistIntent/playlist: a
            # resposta livre ("drip") precisa cair no _ask (IA/fuzzy),
            # que e o caminho que entende nome falado de playlist.
            return _elicit(
                "Qual playlist você quer ouvir?",
                reprompt="Diga o nome da playlist.",
            )
        try:
            coll: Collection | None
            # One budget for the whole lookup (finding the playlist, then its songs): each
            # call has its own timeout, but two slow ones would miss Alexa's ~8 s.
            _budget = COLLECTION_BUDGET if deadline is None else min(
                COLLECTION_BUDGET, deadline - time.monotonic())
            if _budget <= 0:
                raise TimeoutError
            async with asyncio.timeout(_budget):
                if name == "PlayLikedIntent":
                    coll = await self.catalog.liked_songs()
                elif name == "PlayPlaylistIntent":
                    coll = await self.catalog.playlist(wanted)
                else:
                    coll = await self.catalog.mix(wanted or "supermix")
        except SignInRejected:
            return r.build(SIGN_IN_REJECTED) if self._gen_current(device, gen) else r.empty()
        except NotSignedIn:
            return r.build(SIGN_IN_FIRST) if self._gen_current(device, gen) else r.empty()
        except TimeoutError:
            if deadline is not None and time.monotonic() >= deadline:
                raise
            if not self._gen_current(device, gen):
                return r.empty()
            log.warning("loading %s took too long", name)
            METRICS.youtube_errors.inc()
            return r.build("Desculpa, o YouTube Music está lento agora. Tenta de novo.")
        except Exception:
            if not self._gen_current(device, gen):
                return r.empty()
            log.exception("loading %s failed", name)
            METRICS.youtube_errors.inc()
            return r.build("Desculpa, não consegui falar com o YouTube Music. Tenta de novo.")
        if not self._gen_current(device, gen):
            log.info("collection superseded, not playing: %r", wanted)
            return r.empty()
        if coll is None:
            what = f"uma playlist chamada {wanted}" if name == "PlayPlaylistIntent" else "esse mix"
            return r.build(f"Desculpa, não encontrei {what} na sua biblioteca.")
        if not coll.tracks:
            return r.build(f"A playlist {coll.title} não tem músicas que eu consiga tocar.")
        self.resolver.warm(coll.tracks[0].video_id)
        lock = await self._acquire(device, deadline) if gen is not None else None
        try:
            if gen is not None:
                if not self._gen_current(device, gen):
                    log.info("collection superseded at dispatch: %r", wanted)
                    return r.empty()
                state = self.store.get(device)
            state.loop = False  # pedido novo deu certo: desliga o loop (Arthur, 2026-12-29)
            state.replace(coll.tracks, self.cfg.max_queue)
            state.failures = 0
            state.source = {
                "PlayLikedIntent": "Músicas curtidas",
                "PlayPlaylistIntent": f"Playlist: {coll.title}",
            }.get(name, f"Mix: {coll.title}")
            state.source_kind = "library"
            _resp = r.build(f"Tocando {coll.title}.", directives=[self._play(state, 0)])
            if gen is not None:
                self.store.put(device, state)
            return _resp
        finally:
            if lock is not None:
                lock.release()

    async def _like_timed(self, state: PlayerState,
                          envelope: dict[str, Any] | None = None) -> r.Response:
        """Like with a 3 s cap that does not lie on timeout.

        Cancelling the await does not cancel the thread: a like that
        was already executing may still land. So on timeout we set the
        cooperative cancel (stops it if still queued), remember the
        track as uncertain, say we do not know, and never repeat the
        like for that track -- repeating could not un-like anyway and
        would only risk confusion.
        """
        import threading as _threading
        cur, _playing, _off, known = self._real_current(envelope, state)
        _pending = getattr(self, "_like_uncertain", None)
        if not isinstance(_pending, dict):
            _pending = self._like_uncertain = {}
        _now = time.time()
        for _vid in [v for v, ts in _pending.items() if _now - ts > 600]:
            del _pending[_vid]
        if known and cur is not None and cur.video_id in _pending:
            return r.build("Ainda não sei se a curtida anterior entrou, "
                           "então não vou repetir.")
        _cancel = _threading.Event()
        try:
            return await asyncio.wait_for(
                self._like(state, envelope, cancel=_cancel), 3.0)
        except TimeoutError:
            _cancel.set()  # stops it if still queued in the pool
            if known and cur is not None:
                _pending[cur.video_id] = _now
            log.warning("like timed out (uncertain): %s",
                        cur.video_id if cur is not None else "?")
            return r.build("Demorou demais e não sei se a curtida entrou. "
                           "Não vou repetir pra não bagunçar.")

    async def _like(self, state: PlayerState,
                    envelope: dict[str, Any] | None = None,
                    cancel: Any = None) -> r.Response:
        # Like what the Echo is really playing (envelope token), not a
        # possibly stale state.current.
        cur, _playing, _off, known = self._real_current(envelope, state)
        if not known:
            return r.build("Não consegui identificar o que está tocando.")
        if cur is None:
            return r.build("Não está tocando nada.")
        try:
            try:
                _coro = self.catalog.like(cur.video_id, cancel)
            except TypeError:
                _coro = self.catalog.like(cur.video_id)
            await _coro
        except SignInRejected:
            return r.build(SIGN_IN_REJECTED)
        except NotSignedIn:
            return r.build(SIGN_IN_FIRST)
        except Exception:
            log.exception("like failed")
            return r.build("Desculpa, não consegui falar com o YouTube Music.")
        return r.build(f"Adicionei {cur.title} às suas músicas curtidas.")

    def _clear(self, envelope: dict[str, Any], state: PlayerState, device: str) -> r.Response:
        """Stop, and forget what this Echo was playing: its now playing and its queue."""
        cur = state.current
        if cur is not None and state.playing and self.history:
            audio = (envelope.get("context") or {}).get("AudioPlayer") or {}
            offset = state.offset_ms
            if state.index_from_token(audio.get("token")) == state.index:
                offset = _offset_ms(audio.get("offsetInMilliseconds"), offset)
            self.history.ended(device, cur.video_id, "stopped", offset)
        state.clear()
        state.since = time.time()
        self._undo.pop(device)
        speech = "Parei e limpei a fila." if cur is not None else "A fila já está vazia."
        return r.build(speech, directives=[r.clear_all()])

    def _resume(self, envelope: dict[str, Any], state: PlayerState, *, speak: bool) -> r.Response:
        if not state.current:
            return (
                _elicit(
                    "Não tem nada para continuar. Diga uma música, ou "
                    "escolha uma no painel do meu som primeiro.",
                    reprompt="O que você quer ouvir?",
                )
                if speak
                else r.empty()
            )
        audio = (envelope.get("context") or {}).get("AudioPlayer") or {}
        index, offset = state.index, state.offset_ms
        picked = state.position_of(state.pending) if state.pending else None
        if picked is not None:
            # "Play now" was picked on the dashboard while paused: resuming plays it.
            index, offset = picked, 0
        elif state.finished:
            # The song already played to its end: go on to the next one, or start it over.
            nxt = state.next_index()
            index, offset = (nxt if nxt is not None else state.index), 0
        elif state.index_from_token(audio.get("token")) == state.index:
            offset = _offset_ms(audio.get("offsetInMilliseconds"), offset)
        directive = self._play(state, index, offset_ms=offset)
        return r.build(directives=[directive]) if speak else r.only(directive)

    async def _skip(self, state: PlayerState, *, forward: bool, speak: bool) -> r.Response:
        if not state.current:
            return r.build("Não está tocando nada.") if speak else r.empty()
        if forward and state.loop:
            idx = state.index + 1 if state.index + 1 < len(state.tracks) else None
        else:
            idx = state.next_index() if forward else state.previous_index()
        if idx is None and forward:
            # Manual skip beats loop: at the last track, extend with radio
            # instead of repeating/end-of-queue. Loop stays for auto-advance
            # only if top_up finds nothing (then it really is the end).
            _was_loop = state.loop
            state.loop = False
            await self._top_up(state)
            idx = state.next_index()
            state.loop = _was_loop  # skipping is not a loop-off command
        if idx is None:
            msg = "Essa é a última música da fila." if forward else "Essa é a primeira música da fila."
            return r.build(msg) if speak else r.empty()
        directive = self._play(state, idx)
        if speak:
            return r.build(directives=[directive])
        return r.only(directive)

    async def _requeue_next_timed(self, state: PlayerState) -> list[dict[str, Any]]:
        try:
            return await asyncio.wait_for(self._requeue_next(state), 3.5)
        except TimeoutError:
            log.warning("requeue_next timed out")
            # The Echo still holds the old next song, which no longer
            # matches shuffle/loop: drop it locally and on the Echo
            # instead of pretending it is still the right next.
            state.enqueued = ""
            return [r.clear_enqueued()]

    async def _requeue_next(self, state: PlayerState) -> list[dict[str, Any]]:
        """Swap the song the Echo has queued next for the new next song.

        The Echo usually asked for its next song (PlaybackNearlyFinished, sent once per song)
        long before the user says "shuffle", so a bare ClearQueue would leave nothing to play
        when the current song ends. REPLACE_ENQUEUED swaps it without touching the current one.
        If nothing is queued yet, nothing is needed: PlaybackNearlyFinished will ask, and get
        the right song (sending one now would queue a song twice).
        """
        if not state.current or not state.enqueued:
            return []
        nxt = state.next_index()
        if nxt is None:
            await self._top_up(state)  # e.g. loop off on the last song: carry on with radio
            nxt = state.next_index()
        if nxt is None:
            state.enqueued = ""
            return [r.clear_enqueued()]
        return [self._play(state, nxt, behavior="REPLACE_ENQUEUED")]

    # --- playback events (no speech allowed) --------------------------------------------------
    async def _audio_event(
        self, event: str, request: dict[str, Any], state: PlayerState, device: str
    ) -> r.Response:
        token = request.get("token")
        idx = state.index_from_token(token)
        offset = _offset_ms(request.get("offsetInMilliseconds"), 0)
        track = state.tracks[idx] if idx is not None else None
        # Delayed event for an old track (idx behind) or a future one
        # (idx past the next song) must not rewind/jump the state,
        # clear the enqueued song or swap the next one. Legit events
        # are for the current song, the auto-advance next song, or
        # the song the Echo has lined up (enqueued, wherever it sits
        # after a shuffle/insert).
        if idx is not None and track is not None and idx != state.index \
                and idx != state.next_index() \
                and state.enqueued != track.video_id:
            log.info("ignoring stale %s for index %d (at %d)",
                     event, idx, state.index)
            return r.empty()
        match event:
            case "PlaybackStarted":
                state.enqueued = ""  # what the Echo had lined up is what's starting now
                jump = self._pending_jump(state, track)
                if jump is not None:
                    return r.only(jump)
                if idx is not None and track is not None:
                    _recent = getattr(self, "_track_failures", {})
                    _last_fail = _recent.get(track.video_id, (0, 0.0))[1]
                    state.index, state.offset_ms = idx, offset
                    if time.time() - _last_fail > 120:
                        state.failures = 0  # same track failing again keeps counting
                    state.finished = False
                    self._now(state, playing=True, position_ms=offset)
                    # A start part-way through the song is a resume, not a new play.
                    resumed = offset > 0 and bool(
                        self.history and self.history.resumed(device, track.video_id)
                    )
                    if not resumed:
                        METRICS.songs_started.inc()
                        if self.history:
                            self.history.started(device, track, state.source_of(idx))
                        self._in_background(self.catalog.played(track.video_id))
                    self._warm_next(state)
            case "PlaybackStopped":
                if idx is not None and track is not None:
                    state.index = idx
                    state.offset_ms = offset
                    self._now(state, playing=False, position_ms=offset)
                    if self.history:
                        self.history.ended(device, track.video_id, "stopped", offset)
            case "PlaybackFinished":
                if idx is not None and track is not None:
                    self._now(state, playing=False, position_ms=offset)
                    state.index = idx
                    state.finished, state.offset_ms = True, 0
                    if self.history:
                        full = track.duration * 1000 if track.duration else None
                        self.history.ended(device, track.video_id, "finished", full or offset)
            case "PlaybackNearlyFinished":
                if idx is None:
                    return r.empty()
                state.index = idx
                state.playing = True
                state.finished = False
                state.offset_ms = offset
                state.position_ms = offset
                state.since = time.time()
                nxt = state.next_index()
                if nxt is None:
                    await self._top_up(state)
                    nxt = state.next_index()
                if nxt is not None:
                    directive = self._play(state, nxt, behavior="ENQUEUE", expected_previous=token)
                    return r.only(directive)
            case "PlaybackFailed":
                err = request.get("error") or {}
                log.warning(
                    "Echo could not play %s: %s", token, err.get("message") or err.get("type")
                )
                METRICS.playback_failures.inc()
                if idx is None or track is None:
                    return r.empty()
                playing = request.get("currentPlaybackState") or {}
                still_playing = bool(
                    playing.get("playerActivity") == "PLAYING"
                    and playing.get("token")
                    and playing.get("token") != token
                )
                if not still_playing:  # a queued song failing doesn't stop the playing one
                    self._now(state, playing=False, position_ms=offset)
                if self.history:
                    self.history.ended(device, track.video_id, "failed", offset)
                self.resolver.invalidate(track.video_id)
                if state.pending == track.video_id:
                    state.pending = ""  # a picked song that fails is skipped, not retried
                if state.enqueued == track.video_id:
                    state.enqueued = ""
                state.failures += 1
                _tf = getattr(self, "_track_failures", None)
                if _tf is None:
                    _tf = self._track_failures = {}
                _cnt, _when = _tf.get(track.video_id, (0, 0.0))
                _cnt = _cnt + 1 if time.time() - _when < 300 else 1
                _tf[track.video_id] = (_cnt, time.time())
                if _cnt >= MAX_FAILURES_IN_A_ROW:
                    log.warning("track %s failed %d times; stopping loop retry", track.video_id, _cnt)
                    return r.empty()
                if state.failures >= MAX_FAILURES_IN_A_ROW:
                    log.warning("%d songs failed in a row; stopping", state.failures)
                    return r.empty()
                after = self._index_after(state, idx)
                if after is None:
                    await self._top_up(state)
                    after = self._index_after(state, idx)
                if after is None:
                    return r.empty()
                if still_playing:
                    # The song queued *next* failed while another still plays: queue the one
                    # after it instead, without cutting off what's playing.
                    return r.only(self._play(state, after, behavior="REPLACE_ENQUEUED"))
                jump = self._pending_jump(state, None)  # e.g. "skip now" from the dashboard
                if jump is not None:
                    return r.only(jump)
                state.index = idx
                return r.only(self._play(state, after))
        return r.empty()

    async def _button(
        self, command: str, envelope: dict[str, Any], state: PlayerState
    ) -> r.Response:
        match command:
            case "PlayCommandIssued":
                return self._resume(envelope, state, speak=False)
            case "PauseCommandIssued":
                self._mark_stopped(envelope, state)
                return r.only(r.stop())
            case "NextCommandIssued":
                return await self._skip(state, forward=True, speak=False)
            case "PreviousCommandIssued":
                return await self._skip(state, forward=False, speak=False)
        return r.empty()

    # --- from the dashboard's player ----------------------------------------------------------
    async def dashboard_queue(
        self, device: str, tracks: list[Track], mode: str, source: str
    ) -> dict[str, Any]:
        """Queue songs on an Echo: ``next``, ``queue`` (at the end), ``now`` or ``radio``.

        Alexa only lets a skill change playback in reply to the Echo, so nothing changes this
        instant: the songs play when the current one ends, and ``now`` jumps to the first one
        at the Echo's next playback event (if it had already lined up another song).
        ``radio`` is ``now`` that also swaps everything after the pick for radio based on it
        (``dashboard_undo`` puts the old songs back).

        An idle Echo (cleared, or not heard from for hours) gets a new queue whatever the
        mode: the picks, then radio. "Alexa, ask my tunes to continue" starts it.
        """
        if mode not in ("next", "queue", "now", "radio"):
            raise ValueError("modo deve ser next, queue, now ou radio")
        if not tracks:
            raise ValueError("nenhuma música para enfileirar")
        # No gen bump yet: a dashboard action that then fails (same song,
        # nothing to undo, queue full) must not cancel a pending voice
        # ask. The bump happens under the lock, only once it succeeds;
        # an ask waiting on the lock then sees the newer generation.
        async with self._lock_for(device):
            state = self.store.get(device)
            if state.idle(self.store.updated(device), time.time()):
                _out = self._ready(device, state, tracks, source)
                self._bump_gen(device)
                return _out
            if mode == "radio":
                _out = self._radio_after(device, state, tracks, source)
                self._bump_gen(device)
                return _out
            # "next" means right after whatever the Echo plays next: if it has already lined
            # up a song, after that one (or the pick would be skipped when it starts). "now"
            # goes right after the current song and jumps there at the Echo's next event.
            placed = state.insert(
                tracks,
                at_end=mode == "queue",
                max_len=self.cfg.max_queue,
                after_enqueued=mode == "next",
            )
            first = next(iter(t for t in tracks if state.position_of(t.video_id) is not None), None)
            if mode == "now" and first is not None and first != state.current:
                state.pending = first.video_id
            if placed:
                if mode != "queue":
                    state.source = source
                self.store.put(device, state)
                self._warm_next(state)
                self._bump_gen(device)
        note = ("Toca depois da música atual." if mode != "queue"
                else "Adicionado ao fim da fila.")
        wanted = len({t.video_id for t in tracks})
        if placed < wanted:
            note += f" A fila está cheia: couberam {placed} de {wanted} músicas."
        return {"placed": placed, "note": note}

    def _ready(
        self, device: str, state: PlayerState, tracks: list[Track], source: str
    ) -> dict[str, Any]:
        """A new queue on an idle Echo, played from the start by "ask my tunes to continue"."""
        state.replace(tracks, self.cfg.max_queue)
        state.failures = 0
        state.source = source
        state.source_kind = "web"
        state.playing = False
        state.position_ms = 0
        state.since = time.time()
        self._undo.pop(device)
        self.store.put(device, state)
        first = state.current
        if first is not None:
            self.resolver.warm(first.video_id)
            # Radio after the last pick as picked (shuffle on mixes the queue itself).
            seed = next(t for t in reversed(tracks) if state.position_of(t.video_id) is not None)
            self._in_background(self._fill_radio(device, state.rev, seed))
        return {
            "placed": len(state.tracks),
            "ready": True,
            "note": "Pronto. Diga “Alexa, peça para meu som continuar” para começar.",
        }

    def _radio_after(
        self, device: str, state: PlayerState, tracks: list[Track], source: str
    ) -> dict[str, Any]:
        """Play the picks after the current song, then radio based on the last of them,
        instead of what was up next."""
        cur = state.current
        assert cur is not None
        picks = [t for t in tracks if t.video_id != cur.video_id]
        if not picks:
            raise ValueError("Essa música já está tocando.")
        old_pending = state.pending
        removed = state.replace_upcoming(picks, self.cfg.max_queue)
        self._undo.set(
            device, _Undo(removed, picks[0].video_id, old_pending, state.rev, state.source)
        )
        state.pending = picks[0].video_id
        state.source = source
        self.store.put(device, state)
        self._warm_next(state)
        self._in_background(self._fill_radio(device, state.rev, state.tracks[-1], seed_last=True))
        return {
            "placed": len(state.tracks) - state.index - 1,
            "undo": True,
            "note": "Plays after the current song, then radio based on it.",
        }

    async def dashboard_undo(self, device: str) -> str:
        """Put back the songs that were up next before "Play + radio"."""
        async with self._lock_for(device):
            saved = self._undo.get(device)
            state = self.store.get(device)
            cur = state.current
            if saved is None or cur is None:
                raise LookupError("Não há nada para desfazer.")
            if saved.rev != state.rev:  # a new queue was started since (voice, or a clear)
                self._undo.pop(device)
                raise LookupError("Outra coisa tocou depois, então não há nada para desfazer.")
            self._undo.pop(device)
            head: list[Track] = []
            j = state.position_of(state.enqueued) if state.enqueued else None
            if j is not None and j > state.index:
                # The Echo has already lined up a song (the pick, or radio after it): it plays
                # that whatever we do, so keep it next, or the Echo stops after it.
                head = [state.tracks[j]]
            state.replace_upcoming(head + saved.upcoming, self.cfg.max_queue)
            back = saved.pending and state.position_of(saved.pending) is not None
            state.pending = saved.pending if back else ""
            state.source = saved.source  # "Playing from" goes back too
            self.store.put(device, state)
            self._warm_next(state)
            self._bump_gen(device)  # only a successful undo beats an ask
            return "Voltei com o que estava na fila."

    async def dashboard_clear(self, device: str) -> list[str]:
        """Forget an Echo's queue from the web; returns the songs the Echo still has (the
        caller may cut their streams). Alexa doesn't let a skill stop an Echo unasked, so
        it finishes what it already has, and its events for those songs are ignored."""
        async with self._lock_for(device):
            state = self.store.get(device)
            held = [state.current.video_id] if state.current else []
            if state.enqueued:
                held.append(state.enqueued)
            playing = state.playing
            state.clear()
            state.since = time.time()
            self._undo.pop(device)
            self.store.put(device, state)
            self._bump_gen(device)
            return held if playing else []

    async def dashboard_skip(self, device: str) -> str | None:
        """Mark the next song to jump to; returns the current song's ID (whose stream the
        caller cuts, so the Echo moves on)."""
        async with self._lock_for(device):
            state = self.store.get(device)
            cur = state.current
            if cur is None:
                return None
            nxt = state.next_index()
            if nxt is None:
                await self._top_up(state)
                nxt = state.next_index()
            if nxt is not None and not state.pending:
                state.pending = state.tracks[nxt].video_id
            self.store.put(device, state)
            self._bump_gen(device)  # cur existed: the skip is real
            return cur.video_id

    def _pending_jump(self, state: PlayerState, started: Track | None) -> dict[str, Any] | None:
        """A song is starting but the dashboard asked for another one: switch to it now."""
        if not state.pending:
            return None
        if started is not None and started.video_id == state.pending:
            state.pending = ""
            return None
        j = state.position_of(state.pending)
        state.pending = ""
        if j is None:
            return None
        return self._play(state, j)

    # --- helpers --------------------------------------------------------------------------------
    def _play(
        self,
        state: PlayerState,
        index: int,
        *,
        behavior: str = "REPLACE_ALL",
        offset_ms: int = 0,
        expected_previous: str | None = None,
    ) -> dict[str, Any]:
        track = state.tracks[index]
        if behavior == "REPLACE_ALL":
            state.index = index
            # Anything played on purpose (voice, buttons, a new queue) beats an older pick,
            # and REPLACE_ALL empties the Echo's own queue.
            state.pending = ""
            state.enqueued = ""
            # Local state now, not when PlaybackStarted eventually lands:
            # whats-playing/complaint/like read this meanwhile.
            state.playing = True
            state.finished = False
            state.offset_ms = max(0, offset_ms)
            state.position_ms = max(0, offset_ms)
            state.since = time.time()
        else:
            state.enqueued = track.video_id
        self.resolver.warm(track.video_id)
        return r.play(
            track,
            url=self.stream_url(track.video_id),
            token=state.token(index),
            behavior=behavior,
            offset_ms=offset_ms,
            expected_previous=expected_previous,
        )

    def stream_url(self, video_id: str, ttl_seconds: int | None = None) -> str:
        t = tokens.make(
            self.cfg.stream_secret, video_id, ttl_seconds or self.cfg.stream_ttl_seconds
        )
        return f"{self.cfg.base_url}/stream/{t}.m4a"

    @staticmethod
    def _now(state: PlayerState, *, playing: bool, position_ms: int) -> None:
        state.playing = playing
        state.position_ms = position_ms
        state.since = time.time()

    def _in_background(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    @staticmethod
    def _index_after(state: PlayerState, idx: int) -> int | None:
        if state.loop and state.tracks:
            return idx
        if idx + 1 < len(state.tracks):
            return idx + 1
        return None

    def _warm_next(self, state: PlayerState) -> None:
        nxt = state.next_index()
        if nxt is not None:
            self.resolver.warm(state.tracks[nxt].video_id)

    async def _top_up(self, state: PlayerState, budget: float = 3.0) -> None:
        """Queue ran out: keep the music going with radio based on the current song."""
        if state.loop or not state.current or budget <= 0:
            return
        try:
            more = await asyncio.wait_for(
                self.catalog.radio(state.current.video_id, self.cfg.radio_length),
                min(3.0, budget))
        except Exception as exc:
            log.warning("could not extend the queue: %s", exc)
            return
        state.extend(more, self.cfg.max_queue)


@dataclass(frozen=True, slots=True)
class _Undo:
    upcoming: list[Track]  # what was after the current song
    pick: str  # the song "Play + radio" put next
    pending: str  # the earlier pick it replaced, if any
    rev: int  # the queue it applies to: a newer queue can't be undone into
    source: str  # where the queue came from before ("Asked for ...")


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t).split())

_GENEROS = ("sertanejo", "rap geek", "rap", "phonk", "funk", "rock", "pop", "jazz", "mpb",
            "pagode", "forro", "eletronica", "lofi", "gospel", "trap", "eurobeat",
            "samba", "reggae", "metal", "punk", "blues", "classica")

def _elicit(speech: str, *, reprompt: str = "Pode falar.",
            intent: str = "AskIntent", slot: str = "query") -> r.Response:
    """Ask a question and keep listening for the free-text answer.

    A bare reprompt without Dialog.ElicitSlot does not reliably reopen
    the slot on the Echo; every question we ask goes through here.
    """
    return r.build(speech, reprompt=reprompt, directives=[{
        "type": "Dialog.ElicitSlot", "slotToElicit": slot,
        "updatedIntent": {"name": intent, "confirmationStatus": "NONE",
                          "slots": {slot: {"name": slot,
                                           "confirmationStatus": "NONE"}}},
    }], end_session=False)


def _complaint_kind(text: str) -> str | None:
    """"reject" (dislike), "skip" (neutral next), or None.

    Fullmatch on the whole spoken phrase: "nao gostei", "tira essa
    musica por favor", "nao quero ouvir essa" complain; "toca nao
    gostei de voce" and "musica chamada tira essa roupa" are song
    requests and never match. Neutral skips ("proxima musica", "pula
    essa", "troca de musica") still skip, but must not teach the
    6 h rejection -- the song may be exactly the right one.
    """
    t = _norm(text)
    for _ in range(3):
        t2 = re.sub(r"^(alexa|meu som|por favor|por gentileza) ", "", t)
        t2 = re.sub(r" (por favor|por gentileza|agora|ai|viu)$", "", t2).strip()
        if t2 == t:
            break
        t = t2
    _essa = r"(essa|isso|essa musica|essa faixa|essa daqui|isso dai|essa musica ai)"
    if re.fullmatch(
        r"(nao gostei|nao curti)( muito| nada| nao| dessa| disso| dessa ai"
        r"| dessa musica| dessa faixa| dessa musica ai){0,2}"
        r"|nao (to|tou|estou) gostando( dessa| disso| dessa musica| dessa faixa)?"
        r"|nao quero( mais)? (essa|isso|ouvir essa|ouvir isso|ouvir essa musica"
        r"|essa musica|essa faixa)"
        r"|para de tocar (essa|isso)( musica| faixa)?"
        r"|para (essa|isso)( musica| faixa)?"
        r"|nao aguento( mais)? essa( musica)?"
        r"|chega dessa( musica)?|para com essa( musica)?"
        r"|(odeio|detesto) essa( musica| faixa)?"
        r"|essa nao|nao essa|essa musica nao"
        r"|essa musica e (ruim|pessima|chata|horrivel)( demais| pra caramba)?"
        r"|que musica (ruim|pessima|chata|horrivel)( demais| pra caramba)?"
        r"|musica (ruim|pessima|chata|horrivel)( demais| pra caramba)?", t):
        return "reject"
    if re.fullmatch(
        r"(tira|pula|troca|muda) " + _essa + r"( da fila| dai)?"
        r"|(tira|pula|troca|muda) de musica"
        r"|pula pra proxima( musica)?|vai pra proxima( musica)?"
        r"|proxima musica|proxima", t):
        return "skip"
    return None


def _complaint(text: str) -> bool:
    return _complaint_kind(text) is not None


def _quick_skip(state: PlayerState) -> bool:
    """Current track only just started (<15 s in): a skip then probably
    means the search picked wrong, same signal as pause/next intent."""
    try:
        if not state.current:
            return False
        if state.playing and state.since:
            pos = state.position_ms + max(0.0, time.time() - state.since) * 1000
        else:
            pos = state.offset_ms or state.position_ms
        return 0 < pos < 15000
    except Exception:
        return False


def _whats_playing_ask(text: str) -> bool:
    """Free-text "what is playing?" -- answered from state in _ask."""
    t = _norm(text)
    for _ in range(3):
        t2 = re.sub(r"^(alexa|meu som|por favor|por gentileza) ", "", t)
        t2 = re.sub(r" (por favor|por gentileza|agora|ai|viu)$", "", t2).strip()
        if t2 == t:
            break
        t = t2
    return bool(re.fullmatch(
        r"(que|qual) musica (e essa|esta tocando|ta tocando|tocando)"
        r"|(que|qual) musica e essa que (esta|ta) tocando"
        r"|o que (esta|ta) tocando( agora)?"
        r"|quem (canta|toca) (essa musica|essa|isso)"
        r"|como (se )?chama essa musica"
        r"|qual (e )?o nome dessa musica"
        r"|que musica e essa ai", t))


def _chat_marker(text: str, history: list | None = None) -> bool:
    """Spoken text that really is conversation, not a song name.

    Gate for AI chat: without a question/conversation marker a
    hallucinated chat decision becomes a song search of the spoken
    text ("rotina brasileira" is a song, never a topic).

    Balance: a greeting only counts as the whole short phrase
    ("oi", "oi tudo bem" -- "oi amor" can be a title), and a question
    word only counts with question structure ("quem sou eu",
    "qual a capital da franca", "capital da franca", "data de hoje"
    are chat; a bare "quem"/"qual" inside a title is not).
    """
    if _whats_playing_ask(text):
        return True
    if "?" in text:
        return True
    t = _norm(text)
    if not t:
        return False
    # Greeting/thanks/bye as the whole phrase (optionally + "tudo bem").
    if re.fullmatch(
            r"(oi|ola|e ai|fala ai|bom dia|boa tarde|boa noite|"
            r"tudo bem|como vai|como voce esta|obrigado|obrigada|"
            r"muito obrigado|muito obrigada|valeu|tchau|ate mais)"
            r"( tudo bem| como vai| como voce esta)?", t):
        return True
    # Noun-phrase questions people actually say without a verb.
    if re.search(r"\b(capital (da|do|de)|data de hoje|dia de hoje|"
                 r"hora(s)? agora|que dia e|que horas sao|previsao do tempo|"
                 r"temperatura (de|em|agora))\b", t):
        return True
    # Question structure: interrogative + verb, or explicit ask verbs.
    if re.search(
            r"^(qual|quais) (e|foi|era|sao|fica|o|a|os|as)\b"
            r"|^(quando|onde) (e|foi|era|fica|esta|estao|voce)\b"
            r"|^(quem) (e|sou|foi|era|esta)\b"
            r"|^(quanto|quanta|quantos|quantas) (e|custa|vale|tempo|anos)\b"
            r"|^o que (e|foi|significa|voce|aconteceu)\b"
            r"|^por ?que\b"
            r"|^como (voce|assim|funciona|faco|fazer|esta|vai|e que)\b"
            r"|\b(sera que|voce sabe|voce conhece|voce gosta|voce acha|"
            r"voce pode|voce consegue|me explica|explica pra mim|"
            r"me conta|conta uma|conta ai|me fala|me diz|me ajuda|"
            r"traduz|traduza|calcula|resume|resuma|"
            r"vamos conversar|conversa comigo|fala comigo)\b", t):
        return True
    # Follow-up only after a CHAT turn ("e amanha" after a date chat);
    # after a song, the same words are a new request, not conversation.
    if history:
        _last = history[-1]
        _dec = _last[1] if isinstance(_last, (list, tuple)) and len(_last) > 1 else None
        _last_chat = (isinstance(_dec, (list, tuple)) and len(_dec) > 0
                      and _dec[0] == "chat")
        if _last_chat and (t.startswith("e ") or t in (
                "continua", "serio", "verdade", "entendi", "ok", "ta",
                "sim", "nao", "e ai", "depois", "e depois")):
            return True
    return False


def _genre_ask(t: str) -> str | None:
    """Genre if the (normalised) phrase is just a genre ask, else None.

    Filler comes off ("quero ouvir um sertanejo", "toca sertanejo pra
    mim" -> "sertanejo"); a title merely containing a genre word
    ("rock and roll", "musica rock") is not a genre ask.
    """
    _changed = True
    while _changed:
        _changed = False
        for pre in ("quero ouvir ", "toca ", "tocar ", "ouvir ", "um ", "uma ",
                    "o ", "a ", "de ", "radio de ", "radio "):
            if t.startswith(pre) and len(t) > len(pre):
                t = t[len(pre):].strip(); _changed = True; break
        for pre in ("por favor ", "por gentileza "):
            if t.startswith(pre) and len(t) > len(pre):
                t = t[len(pre):].strip(); _changed = True
        for suf in (" pra mim", " para mim", " por favor"):
            if t.endswith(suf):
                t = t[:-len(suf)].strip(); _changed = True
    return t if t in _GENEROS else None

def _fuzzy_decide(text: str, titles: list[str]) -> tuple[str, str]:
    t = _norm(text)
    # Polite suffix is not part of the name: "toca drip por favor" and
    # "curtidas por favor" must decide like "toca drip"/"curtidas".
    _changed_suf = True
    while _changed_suf:
        _changed_suf = False
        for _suf in (" por favor", " por gentileza", " pra mim", " para mim"):
            if t.endswith(_suf) and len(t) > len(_suf):
                t = t[:-len(_suf)].strip(); _changed_suf = True
        for _pre in ("por favor ", "por gentileza "):
            if t.startswith(_pre) and len(t) > len(_pre):
                t = t[len(_pre):].strip(); _changed_suf = True
    # Exact playlist name after a command verb, before article
    # stripping can eat part of the name ("toca a noite" is the
    # playlist "A Noite", not the song "noite").
    _cmd = t
    for _pre in ("quero ouvir ", "toca ", "tocar ", "ouvir ", "bota ", "manda "):
        if _cmd.startswith(_pre):
            _cmd = _cmd[len(_pre):].strip()
            break
    for _title in titles:
        if _cmd and _cmd == _norm(_title):
            return ("playlist", _title)
    _changed = True
    while _changed:
        _changed = False
        for pre in ("quero ouvir a playlist ", "quero ouvir a ", "quero ouvir ", "toca a playlist ",
                    "tocar a playlist ", "toca a ", "tocar a ", "a playlist ", "minha playlist ",
                    "playlist ", "toca ", "tocar ", "ouvir ", "a ", "minha "):
            if t.startswith(pre) and len(t) > len(pre):
                _rest = t[len(pre):].strip()
                # Bare "a"/"minha" only come off if enough is left (or it
                # is a known playlist): "a noite" is a title, not article+rest.
                if pre in ("a ", "minha ") and len(_rest.split()) < 2 \
                        and _rest not in {_norm(x) for x in titles}:
                    continue
                t = _rest; _changed = True; break
    if _complaint(text):
        return ("skip", "")
    if t in ("radio", "quero radio", "toca radio", "tocar radio",
             "ouvir radio", "quero ouvir radio", "uma radio", "radio pra mim"):
        return ("chat", "Radio de que?")
    _genre = _genre_ask(_norm(text))
    if _genre:
        return ("radio", _genre)
    if t.startswith("radio ") and len(t) > len("radio "):
        return ("radio", t.removeprefix("radio ").strip())
    if t in ("", "playlist", "minha playlist", "a playlist",
             "toca", "tocar", "ouvir", "musica"):
        return ("chat", "Qual playlist voce quer ouvir?" if "playlist" in _norm(text) else "O que voce quer ouvir?")
    if t in ("curtidas", "minhas curtidas", "musicas curtidas", "musicas que gostei",
             "as que gostei", "as que eu curti", "o que eu curti", "que eu curti",
             "de curtidas", "playlist de curtidas", "a playlist de curtidas",
             "liked", "favoritas", "favoritos", "minhas favoritas",
             "meus favoritos", "minhas musicas favoritas"):
        return ("liked", "")
    best, score = "", 0.0
    for title in titles:
        nt = _norm(title)
        sc = difflib.SequenceMatcher(None, t, nt).ratio()
        if t and nt and (f" {t} " in f" {nt} " or f" {nt} " in f" {t} ") and min(len(t), len(nt)) / max(len(t), len(nt)) >= 0.7:
            sc = max(sc, 0.85)
        if sc > score:
            best, score = title, sc
    if best and score >= 0.55:
        # "black" nao e a playlist "The Black": substring curta exige match forte
        _nb = _norm(best)
        if _nb != t and min(len(t), len(_nb)) / max(len(t), len(_nb)) < 0.75 and score < 0.9:
            pass
        else:
            return ("playlist", best)
    import re as _re2
    _m = _re2.search(r"(?:musica|song) (?:chamada |called )?(.+)$", t)
    return ("song", _m.group(1) if _m else t)

def _ai_decide(text: str, titles: list[str], history: list | None = None, budget: float = 4.5, deadline: float | None = None) -> tuple[str, str] | None:
    key = os.environ.get("ECHO_TUNES_GEMINI_KEY", "").strip()
    if not key:
        try:
            key = os.environ.get("GEMINI_API_KEY", "").strip() or (Path.home() / ".config/echo-tunes/gemini.key").read_text().strip()
        except Exception:
            key = ""  # Groq is primary; Gemini key is only for the reserve.
    from datetime import datetime as _dt
    from zoneinfo import ZoneInfo as _zi
    _d = _dt.now(_zi("America/Sao_Paulo"))
    _dias = ("segunda-feira", "terca-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sabado", "domingo")
    _now = _dias[_d.weekday()] + _d.strftime(", %d/%m/%Y %H:%M")
    prompt = (
        "Voce e um assistente de voz livre que tambem controla um player de musica. Agora e " + _now + " (America/Sao_Paulo). Responda perguntas normalmente, incluindo data e hora. O usuario falou (transcricao da Alexa, pode ter erros): "
        + json.dumps(text, ensure_ascii=False)
        + "\nPlaylists reais do usuario: " + json.dumps(titles, ensure_ascii=False)
        + ("\nTrocas recentes (contexto, ex.: 'e amanha?', 'outra dele'): " + json.dumps(history, ensure_ascii=False) if history else "")
        + "\nDecida a acao. Responda SOMENTE JSON: {\"action\":\"playlist|song|radio|liked|chat\",\"value\":\"...\"}"
        + "\nRegra: e playlist se ele disser 'playlist' antes do nome, OU se o pedido for somente o nome de uma playlist da lista (ex.: 'drip', 'modo apelão'). Nesse caso action=playlist, value=nome EXATO da lista."
        + "\nQualquer outro pedido que nao seja nome de playlist da lista e musica individual: action=song, value=titulo completo como falado, NUNCA corte o comeco (ex.: 'tipo barba negra', 'tipo hashirama' nao e 'hashirama'). Nao relacione pelo tema."
        + "\nSe pediu musica/artista, action=song e value=busca limpa. Radio de algo: action=radio. Curtidas: action=liked, value vazio."
        + "\nCorrija transcricoes foneticas obvias de artistas/titulos quando o nome corrigido lembrar uma playlist da lista ou um artista conhecido. Se ele disse 'playlist' e o nome lembra uma da lista, escolha essa playlist."
        + "\nSe ele disse 'playlist' e nao casar exato, escolha a playlist mais parecida da lista; nunca responda chat dizendo que nao encontrou."
        + "\nNunca relacione playlist pelo significado/tema: escolha pelo nome parecido com o falado, nao pelo assunto."
        + "\nSe ele disser so 'minha playlist'/'tocar minha playlist' sem nome, action=chat perguntando qual playlist ele quer."
        + "\nTranscricao troca palavras parecidas: 'princess of darkness' provavelmente e a musica 'prince of darkness'."
        + "\nNome de musica sem pergunta e sempre action=song, mesmo que voce nao conheca a musica; nunca responda chat dizendo que nao encontrou."
        + "\nPedido generico de genero/estilo sem musica especifica (ex.: 'rap geek', 'sertanejo'): action=radio, value=genero."
        + "\nREGRA PRINCIPAL: na duvida, e MUSICA. Tudo que ele disser e tratado primeiro como nome de musica (action=song), mesmo que pareca assunto, frase ou tema (ex.: 'rotina brasileira' e a musica Rotina Brasileira, NUNCA um assunto para comentar). So use action=chat se ele claramente fizer uma pergunta ou pedir informacao/conversa (ex.: 'que dia e hoje', 'qual a capital da franca', 'me explica...'). Sem palavra de pergunta, nunca e chat."
        + "\nSe ele fez uma pergunta clara ou quer conversar, action=chat e value=resposta curta e natural em portugues, no maximo 3 frases, sem markdown."
    )
    # Order measured 2026-12-29: Groq 10/10 in 0.59s avg, Gemini 10/10 in
    # 2.2s avg. Groq first, Gemini reserve. Total AI budget ~4.5s so the
    # search still fits Alexa's ~8s deadline.
    import time as _time
    # Absolute deadline from the caller wins: after a wait_for timeout the
    # thread keeps running, and it must not spend provider quota on a
    # decision nobody will use. Checked before every provider call.
    _deadline = deadline if deadline is not None else _time.monotonic() + budget

    def _parse(out):
        """Tolerant JSON extraction + validation; None means unusable."""
        if not isinstance(out, str) or not out.strip():
            return None
        d = None
        try:
            d = json.loads(out)
        except Exception:
            _a, _b = out.find("{"), out.rfind("}")
            if 0 <= _a < _b:
                try:
                    d = json.loads(out[_a:_b + 1])
                except Exception:
                    d = None
        if not isinstance(d, dict):
            return None
        action, value = d.get("action"), d.get("value", "")
        if action not in ("playlist", "song", "radio", "liked", "chat") or not isinstance(value, str):
            return None
        value = value.strip()
        if action != "liked" and not value:
            return None
        _nt = _norm(text)
        if _nt in ("playlist", "minha playlist", "tocar minha playlist", "toca minha playlist"):
            return ("chat", "Qual playlist voce quer ouvir?")
        if action == "liked":
            # Negation never validates liked ("nao gostei dessa musica"
            # is a complaint, not a request for the liked songs).
            if _complaint(text):
                return ("skip", "")
            if re.search(r"\b(nao|nunca|nem|sem|odeio|tira|remove|exclui|apaga)\b(\s+\w+){0,3}?\s+(gostei|curti\w*|favorit\w*|liked)\b", _nt) \
                    or re.search(r"\b(odeio|tira|remove|exclui|apaga)\b", _nt):
                return ("chat", "Entendi, nao vou tocar essa.")
            if not any(w in _nt for w in ("curti", "gostei", "liked", "favorit")):
                return ("song", text.strip()[:200])
        if action == "radio":
            # Only the SPOKEN text validates radio: the AI's own value
            # being a known genre proves nothing. Word boundaries so
            # "pop" does not match inside "popular".
            _neg_radio = re.search(r"\b(nao|nunca|sem)\b(\s+\w+){0,3}?\s+(radio|" +
                                   "|".join(re.escape(g) for g in _GENEROS) + r")\b", _nt)
            # Genre word inside a specific-song request ("toca a musica
            # rock and roll") is a title, not a radio ask: doubt -> song.
            # But an explicit "radio" wins: "toca a radio rock" is radio.
            _specific = re.search(r"\b(musica chamada|a musica|essa musica|toca a|quero ouvir a)\b", _nt) \
                and "radio" not in _nt.split()
            # Legit radio: explicit "radio ..." or a bare genre ask in a
            # natural phrase ("quero ouvir um sertanejo").
            _genre_spoken = _genre_ask(_nt)
            _radio_ok = "radio" in _nt.split() or _genre_spoken is not None
            if _neg_radio or _specific or not _radio_ok:
                return ("song", text.strip()[:200])
            # The AI's value must match what was spoken: "radio" alone
            # asks, a spoken genre wins over a hallucinated one, and a
            # spoken target ("radio de X") replaces a value that does
            # not resemble X.
            if _genre_spoken is not None:
                value = _genre_spoken
            else:
                _toks = _nt.split()
                _target = " ".join(_toks[_toks.index("radio") + 1:])
                _target = re.sub(r"^(de|do|da|um|uma|o|a) ", "", _target)
                _target = re.sub(r" (pra mim|para mim|por favor)$", "", _target).strip()
                if not _target:
                    return ("chat", "Radio de que?")
                _compact = lambda x: re.sub(r"[^a-z0-9]", "", _norm(x))
                _cv, _ct = _compact(value), _compact(_target)
                if _ct not in _cv and _cv not in _ct and \
                        difflib.SequenceMatcher(None, _cv, _ct).ratio() < 0.4:
                    value = _target
        if action == "playlist":
            _spoken_name = re.sub(r"\b(playlist|minha|toca|tocar|quero|ouvir|a|o|de|do|da)\b", " ", _norm(text))
            _spoken_name = " ".join(_spoken_name.split())
            if not _spoken_name:
                return ("chat", "Qual playlist voce quer ouvir?")
            # Even with the word "playlist", the spoken name must resemble
            # the chosen one (a spoken name must not become an unrelated playlist).
            if difflib.SequenceMatcher(None, _spoken_name, _norm(value)).ratio() < 0.4:
                return ("song", text.strip()[:200])
            _exact = [x for x in titles if _norm(x) == _norm(value)]
            if not _exact:
                return None
            value = _exact[0]
        if action in ("song", "radio"):
            # IA as vezes corta o prefixo do titulo ("tipo hashirama"
            # virou "hashirama" e tocou outra musica): restaura.
            _sp, _vl = _norm(text), _norm(value)
            _pm = re.search(r"\b(tipo|vibe|modo) ([a-z0-9]+)", _sp)
            if _pm and not _vl.startswith(_pm.group(1) + " "):
                value = (_pm.group(1) + " " + value).strip()
            value = value[:200]
        if action == "chat" and not _chat_marker(text, history):
            # Hallucinated conversation: no question/greeting marker in
            # what was spoken means it was a song name all along.
            log.info("chat without marker -> song: %r", text)
            return ("song", text.strip()[:200])
        if action == "chat" and len(value) > 600:
            _cut = value[:600]
            _ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", _cut) if m.end() > 100]
            value = _cut[:_ends[-1]] if _ends else _cut.rstrip() + "..."
        return (action, value)

    if _deadline - _time.monotonic() < 0.3:
        log.warning("ai deadline passed, not calling groq")
        return None
    # 120b first, 20b second: free-tier limits are
    # per model, so the 20b adds its own daily quota before Gemini.
    try:
        gkey = os.environ.get("GROQ_API_KEY", "").strip() or (Path.home() / ".config/echo-tunes/groq.key").read_text().strip()
    except Exception:
        gkey = ""
    for _gmodel in ("openai/gpt-oss-120b", "openai/gpt-oss-20b") if gkey else ():
        _left = _deadline - _time.monotonic()
        if _left < 0.8:
            log.warning("ai budget exhausted, skipping %s", _gmodel)
            break
        try:
            gbody = json.dumps({"model": _gmodel, "temperature": 0, "max_tokens": 1000,
                                "messages": [{"role": "user", "content": prompt}]}).encode()
            greq = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions",
                data=gbody, headers={"Content-Type": "application/json",
                                     "Authorization": "Bearer " + gkey, "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(greq, timeout=min(1.6, _left)) as resp:
                _decision = _parse(json.load(resp)["choices"][0]["message"]["content"])
            if _decision is not None:
                if _gmodel != "openai/gpt-oss-120b":
                    log.info("groq reserve used: %s", _gmodel)
                return _decision
            log.warning("groq %s output unusable", _gmodel)
        except Exception as _ge:
            log.warning("groq %s failed: %s", _gmodel, type(_ge).__name__)
    if not key:
        return None
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 300}}).encode()
    for _model in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite"):
        _left = _deadline - _time.monotonic()
        if _left < 0.8:
            log.warning("ai budget exhausted, skipping %s", _model)
            break
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{_model}:generateContent",
            data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=min(1.8, _left)) as resp:
                data = json.load(resp)
            _decision = _parse(data["candidates"][0]["content"]["parts"][0]["text"])
            if _decision is not None:
                log.info("gemini reserve used: %s", _model)
                return _decision
            log.warning("gemini %s output unusable", _model)
        except Exception as _e:
            log.warning("gemini %s failed: %s", _model, type(_e).__name__)
    return None

def _answering(envelope: dict[str, Any]) -> bool:
    """The request answers our question (a conversation is open), not a fresh command."""
    return (envelope.get("session") or {}).get("new") is False


# "... on YouTube": Alexa often hands the whole phrase to the plain play intent's catch-all slot.
_ON_YOUTUBE = re.compile(r"\s*\b(?:on|from|in|using|via|off|no|do|da|pelo|pela|pelo\s+site\s+do)\s+(?:the\s+|o\s+)?you\s?tube\.?$", re.I)


def _youtube_query(query: str) -> tuple[str, bool]:
    """``(query without a trailing "on YouTube", whether it had one)``."""
    stripped = _ON_YOUTUBE.sub("", query).strip()
    return stripped, stripped != query.strip()


def _device_id(envelope: dict[str, Any]) -> str:
    system = (envelope.get("context") or {}).get("System") or {}
    return str((system.get("device") or {}).get("deviceId") or "unknown")


def _slot(intent: dict[str, Any], name: str, *, resolved: bool = False) -> str:
    """A slot's spoken words, or with ``resolved`` the value its synonym maps to.

    E.g. "second mix" is a synonym of "mix 2" in the voice model; only the resolved value
    matches the mix's real title.
    """
    slot = (intent.get("slots") or {}).get(name) or {}
    if resolved:
        for auth in (slot.get("resolutions") or {}).get("resolutionsPerAuthority") or []:
            if (auth.get("status") or {}).get("code") != "ER_SUCCESS_MATCH":
                continue
            for v in auth.get("values") or []:
                value = ((v or {}).get("value") or {}).get("name")
                if value:
                    return str(value).strip()
    return str(slot.get("value") or "").strip()
