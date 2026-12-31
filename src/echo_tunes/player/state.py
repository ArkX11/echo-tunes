"""What each Echo is playing: its queue, position and play modes."""

from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from echo_tunes.music.catalog import Track

# An Echo not heard from this long is idle: the web shows it so, and a pick starts a new queue.
IDLE_AFTER = 6 * 3600


@dataclass(slots=True)
class PlayerState:
    tracks: list[Track] = field(default_factory=list)
    index: int = 0
    shuffle: bool = False
    loop: bool = False
    # Bumped only when the queue is *replaced* (a new request), so tokens from an old queue are
    # ignored. Reordering (shuffle) or trimming keeps it: tokens are matched by song ID.
    rev: int = 0
    offset_ms: int = 0  # where playback stopped, for "resume"
    failures: int = 0  # songs that failed to play in a row
    # For the dashboard and history: where the queue came from and what the Echo is doing.
    source: str = ""  # e.g. 'Asked for "mercedes by clayjars"', 'Playlist: Road Trip'
    source_kind: str = ""  # ask | radio | library | web
    playing: bool = False
    position_ms: int = 0  # playback position at `since`
    since: float = 0.0  # wall-clock time of the last start/stop event
    finished: bool = False  # the current song played to its end (resume starts over/next)
    plays: int = 0  # bumped for every Play directive, so no two streams share a token
    unshuffled: list[str] = field(default_factory=list)  # queue order before shuffle (IDs)
    # A song chosen on the dashboard to play as soon as the Echo lets us (its next event).
    # Cleared by anything newer: a new queue, or a voice/button command that plays a song.
    pending: str = ""
    # The song the Echo has lined up after the current one (we answered PlaybackNearlyFinished
    # with ENQUEUE, or sent REPLACE_ENQUEUED); "" when it has nothing queued. "Play next" goes
    # after it, and a mode change only swaps it when there is one.
    enqueued: str = ""

    def idle(self, updated: float | None, now: float) -> bool:
        """Nothing to play, or no request from the Echo for IDLE_AFTER (``updated`` is the
        store's last write for it), unless the current song could still be playing (a very
        long video sends no events while it plays)."""
        cur = self.current
        if cur is None or updated is None:
            return True
        if now - updated <= IDLE_AFTER:
            return False
        return not (self.playing and cur.duration and now - self.since < cur.duration)

    def source_of(self, index: int) -> str:
        """Why this song is playing, for the history."""
        if self.source_kind in ("ask", "radio") and index > 0 and self.tracks:
            return f"Radio after {self.tracks[0].title}"
        return self.source

    # --- tokens -------------------------------------------------------------------------
    # Alexa hands this back in every playback event, so it identifies queue + position.
    def token(self, index: int | None = None) -> str:
        """A new token for playing ``index``: rev, position, song and a play counter.

        The counter keeps tokens unique when the same song is queued right after itself
        (loop with one song); Alexa rejects an ENQUEUE whose token equals the playing one.
        """
        i = self.index if index is None else index
        if not 0 <= i < len(self.tracks):
            raise IndexError(f"queue index {i} out of range ({len(self.tracks)} tracks)")
        self.plays += 1
        return f"{self.rev}:{i}:{self.tracks[i].video_id}:{self.plays}"

    def index_from_token(self, token: str | None) -> int | None:
        if not token:
            return None
        parts = token.split(":")
        # Cap digit length before int(): a malformed token with >4300 digits
        # would raise ValueError instead of simply not matching.
        if len(parts) == 4 and len(parts[3]) <= 18 and parts[3].isdigit():
            parts = parts[:3]
        if (len(parts) != 3 or len(parts[0]) > 18 or len(parts[1]) > 18
                or not parts[0].isdigit() or not parts[1].isdigit()):
            return None
        rev, i, video = int(parts[0]), int(parts[1]), parts[2]
        if rev != self.rev:
            return None
        if i < len(self.tracks) and self.tracks[i].video_id == video:
            return i
        # Shuffled or trimmed since: find the song by ID (songs in a queue are unique).
        return next((j for j, t in enumerate(self.tracks) if t.video_id == video), None)

    # --- queue --------------------------------------------------------------------------
    @property
    def current(self) -> Track | None:
        return self.tracks[self.index] if 0 <= self.index < len(self.tracks) else None

    def _sanitize_refs(self) -> None:
        """Invariant after any queue mutation: pending/enqueued/unshuffled
        only name songs still in the queue (from_dict enforces it on load;
        mutations must not reintroduce dangling ids that desync the Echo)."""
        ids = {t.video_id for t in self.tracks}
        if self.pending not in ids:
            self.pending = ""
        if self.enqueued not in ids:
            self.enqueued = ""
        if self.unshuffled:
            self.unshuffled = list(dict.fromkeys(v for v in self.unshuffled if v in ids))
        if self.tracks:
            self.index = min(max(self.index, 0), len(self.tracks) - 1)
        else:
            self.index = 0

    def replace(self, tracks: list[Track], max_len: int) -> None:
        first: dict[str, Track] = {}
        for t in tracks:
            first.setdefault(t.video_id, t)  # keep the first copy of each song, in order
        self.tracks = list(first.values())[: max(max_len, 0)]
        self.index = 0
        self.offset_ms = 0
        self.failures = 0
        self.playing = False
        self.position_ms = 0
        self.finished = False
        self.rev += 1
        self.pending = ""  # a pick from the old queue must not hijack the new one
        self.enqueued = ""  # the reply that plays this queue replaces the Echo's whole queue
        self.unshuffled = []
        if self.shuffle:
            # Remember the order even for one song: radio added later is shuffled in.
            self.unshuffled = [t.video_id for t in self.tracks]
            # A new playlist starts on a random song too, not always its first.
            random.shuffle(self.tracks)

    def clear(self) -> None:
        """Forget the queue ("ask my tunes to clear"); shuffle and loop stay as they were.

        ``rev`` moves on, so events for the songs that were playing are ignored."""
        self.tracks = []
        self.index = 0
        self.offset_ms = 0
        self.failures = 0
        self.finished = False
        self.rev += 1
        self.pending = ""
        self.enqueued = ""
        self.unshuffled = []
        self.source = ""
        self.source_kind = ""
        self.playing = False
        self.position_ms = 0

    def replace_upcoming(self, tracks: list[Track], max_len: int) -> list[Track]:
        """Swap every song after the current one for ``tracks``; returns the songs removed.

        The current song keeps playing and its token stays valid (``rev`` doesn't change).
        """
        cur = self.current
        if cur is None:
            self.replace(tracks, max_len)
            return []
        removed = self.tracks[self.index + 1 :]
        if max_len <= 0:
            # No room even for the current song: empty queue (index 0, not
            # the -1 the overflow maths below would produce).
            self.tracks = []
            self.index = 0
            self.enqueued = ""
            self.unshuffled = []
            self._sanitize_refs()
            return removed
        keep = self.tracks[: self.index + 1]
        seen = {t.video_id for t in keep}
        new = [t for t in dict((t.video_id, t) for t in tracks).values() if t.video_id not in seen]
        # The Echo already has `enqueued` lined up: it plays next whatever we
        # swap in, so keep it (first) instead of pretending it was replaced.
        pinned = next((t for t in removed if t.video_id == self.enqueued), None)
        if pinned is not None and pinned.video_id not in {t.video_id for t in new}:
            new = [pinned, *new]
        elif pinned is not None:
            new = [pinned, *[t for t in new if t.video_id != pinned.video_id]]
        new = new[: max(max_len - 1, 0)]
        overflow = len(keep) + len(new) - max_len
        if overflow > 0:
            keep = keep[overflow:]  # drop played songs; the current one is keep's last
        self.tracks = keep + new
        self.index = len(keep) - 1
        if self.shuffle:
            self.unshuffled = [t.video_id for t in self.tracks]
        self._sanitize_refs()
        # Report only songs actually gone: the pinned enqueued song stays
        # in the queue and must not be reported as removed.
        kept_ids = {t.video_id for t in self.tracks}
        return [t for t in removed if t.video_id not in kept_ids]

    def _upcoming_from(self) -> int:
        """Where songs that haven't been lined up yet start: after the current song, or after
        the one the Echo has already queued (it plays that next whatever we do)."""
        j = self.position_of(self.enqueued) if self.enqueued else None
        return j + 1 if j is not None and j > self.index else self.index + 1

    def _truncate_pinned(self, max_len: int, extra_pinned: str = "") -> None:
        """Trim the queue to ``max_len`` without dropping pinned songs.

        The current song and the one the Echo has already lined up
        (``enqueued``) must survive truncation: dropping the enqueued song
        desyncs us from what the Echo will actually play next. Other songs
        (new arrivals at the tail first) are dropped instead, keeping the
        original relative order of everything that stays.
        """
        if max_len <= 0:
            self.tracks = []
            self.index = 0
            self._sanitize_refs()
            return
        if len(self.tracks) <= max_len:
            return
        cur = self.current
        pinned = {v for v in (cur.video_id if cur else "", self.enqueued, extra_pinned) if v}
        kept = list(self.tracks[:max_len])
        kept_ids = {t.video_id for t in kept}
        for t in self.tracks[max_len:]:
            if t.video_id in pinned and t.video_id not in kept_ids:
                # Evict the last non-pinned song kept; if everything kept is
                # pinned (max_len smaller than the pinned set), current and
                # enqueued win over the tail.
                for j in range(len(kept) - 1, -1, -1):
                    if kept[j].video_id not in pinned:
                        kept_ids.discard(kept[j].video_id)
                        kept[j] = t
                        kept_ids.add(t.video_id)
                        break
        order = {t.video_id: n for n, t in enumerate(self.tracks)}
        kept.sort(key=lambda t: order[t.video_id])
        self.tracks = kept
        if cur is not None:
            pos = self.position_of(cur.video_id)
            self.index = pos if pos is not None else min(self.index, len(kept) - 1)
        self._sanitize_refs()

    def extend(self, tracks: list[Track], max_len: int, *, keep_through: str = "") -> int:
        """Append unseen tracks; drop played ones from the front if over max_len.

        With shuffle on, new songs are mixed into what's still to come, but never before
        ``keep_through`` (a song picked to play next) or anything ahead of it.
        """
        known = {t.video_id for t in self.tracks}
        added: list[Track] = []
        for t in tracks:
            if t.video_id not in known:
                known.add(t.video_id)
                added.append(t)
        if self.shuffle and added:
            # Shuffle on: new songs (e.g. radio) are mixed into what's still to come.
            start = self._upcoming_from()
            pinned = self.position_of(keep_through) if keep_through else None
            if pinned is not None:
                start = max(start, pinned + 1)
            rest = self.tracks[start:] + added
            random.shuffle(rest)
            self.tracks[start:] = rest
        else:
            self.tracks.extend(added)
        if self.shuffle:
            self.unshuffled.extend(t.video_id for t in added)
        overflow = len(self.tracks) - max_len
        if overflow > 0:
            drop = min(overflow, self.index)  # never drop the current or upcoming songs
            if drop:
                self.tracks = self.tracks[drop:]
                self.index -= drop
            self._truncate_pinned(max_len, keep_through)
        if self.unshuffled:
            kept = {t.video_id for t in self.tracks}
            self.unshuffled = [v for v in self.unshuffled if v in kept]
        # Truncation above may have dropped some of the new songs again
        # (index near the front, queue over max_len): report only the ones
        # actually in the queue now, like insert() does.
        self._sanitize_refs()
        kept_ids = {t.video_id for t in self.tracks}
        return sum(1 for t in added if t.video_id in kept_ids)

    def insert(
        self, tracks: list[Track], *, at_end: bool, max_len: int, after_enqueued: bool = False
    ) -> int:
        """Put songs right after the current one (or at the end), moving them if queued already.

        With ``after_enqueued``, they go after the song the Echo has already lined up instead
        (it plays that one next whatever we do, so a pick placed before it would be skipped).
        The current song stays where it is and tokens stay valid (they're matched by song).
        Returns how many of the songs are in the queue afterwards.
        """
        cur = self.current
        keep = {cur.video_id} if cur else set()
        if at_end and self.enqueued:
            # The Echo already has this lined up to play next; an at-end
            # insert naming it must not move it to the tail.
            keep.add(self.enqueued)
        anchor = self.index
        if after_enqueued and cur:
            anchor = self._upcoming_from() - 1
            keep.add(self.tracks[anchor].video_id)
        requested = [t for t in dict((t.video_id, t) for t in tracks).values()]
        requested_ids = {t.video_id for t in requested}
        incoming = [t for t in requested if t.video_id not in keep]
        ids = {t.video_id for t in incoming}
        before = [t for t in self.tracks[: anchor + 1] if t.video_id not in ids]
        after = [t for t in self.tracks[anchor + 1 :] if t.video_id not in ids]
        self.tracks = before + after + incoming if at_end else before + incoming + after
        if cur:
            self.index = next(i for i, t in enumerate(self.tracks) if t.video_id == cur.video_id)
        else:
            self.index = 0
        overflow = len(self.tracks) - max_len
        if overflow > 0:
            drop = min(overflow, self.index)
            if drop:
                self.tracks = self.tracks[drop:]
                self.index -= drop
            self._truncate_pinned(max_len)
        kept = {t.video_id for t in self.tracks}
        if self.shuffle:
            # Keep the order to go back to when shuffle is turned off: the user's original
            # order, with the picks after the current song (or at the end).
            order = [v for v in self.unshuffled if v not in ids]
            new = [t.video_id for t in incoming]
            at = len(order)
            if not at_end and cur and cur.video_id in order:
                at = order.index(cur.video_id) + 1
            order[at:at] = new
            self.unshuffled = [v for v in order if v in kept]
            saved = set(self.unshuffled)
            self.unshuffled += [t.video_id for t in self.tracks if t.video_id not in saved]
        self._sanitize_refs()
        kept = {t.video_id for t in self.tracks}
        # Songs already queued (current/enqueued/anchor, filtered out of
        # `incoming` above) are in the queue afterwards too: count every
        # requested song that ended up queued, not only the moved ones.
        return sum(1 for v in requested_ids if v in kept)

    def position_of(self, video_id: str) -> int | None:
        return next((i for i, t in enumerate(self.tracks) if t.video_id == video_id), None)

    def next_index(self) -> int | None:
        # Local patch: loop means repeat the current song (Arthur's expectation),
        # not repeat the whole queue after it ends.
        if self.loop:
            return self.index if 0 <= self.index < len(self.tracks) else None
        nxt = self.index + 1
        return nxt if 0 <= nxt < len(self.tracks) else None

    def previous_index(self) -> int | None:
        if self.index > 0:
            return self.index - 1
        # Loop = repeat current (next_index), nao repeat-queue:
        # anterior na primeira repete a atual, nao pula pra ultima.
        return self.index if self.loop and self.tracks else None

    def set_shuffle(self, on: bool) -> None:
        if on == self.shuffle:
            # Idempotent: turning shuffle off when already off must not
            # reorder the queue from a stale/partial unshuffled list.
            if not on:
                self.unshuffled = []
            return
        if on:
            self.unshuffled = [t.video_id for t in self.tracks]
        self.shuffle = on
        rest = self.tracks[self.index + 1 :]
        # The Echo already has `enqueued` lined up to play next: shuffle
        # (or unshuffle) must not move it, or our queue order stops
        # matching what the Echo will actually play. Pin its slot and
        # reorder only the other upcoming songs around it.
        pin = next((i for i, t in enumerate(rest) if t.video_id == self.enqueued), None) \
            if self.enqueued else None
        others = [t for i, t in enumerate(rest) if i != pin]
        if on:
            random.shuffle(others)
        elif self.unshuffled and {t.video_id for t in self.tracks} <= set(self.unshuffled):
            # Back to the original order, only if the saved order still
            # covers the whole queue; a partial/stale list would scramble.
            rank = {v: n for n, v in enumerate(self.unshuffled)}
            others = sorted(others, key=lambda t: rank.get(t.video_id, 1 << 30))
            self.unshuffled = []
        else:
            self.unshuffled = []
            return
        if pin is not None:
            others.insert(pin, rest[pin])
        self.tracks[self.index + 1 :] = others
        self._sanitize_refs()

    # --- storage ------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "tracks": [t.to_dict() for t in self.tracks],
            "index": self.index,
            "shuffle": self.shuffle,
            "loop": self.loop,
            "rev": self.rev,
            "offset_ms": self.offset_ms,
            "failures": self.failures,
            "source": self.source,
            "source_kind": self.source_kind,
            "playing": self.playing,
            "position_ms": self.position_ms,
            "since": self.since,
            "finished": self.finished,
            "plays": self.plays,
            "unshuffled": self.unshuffled,
            "pending": self.pending,
            "enqueued": self.enqueued,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlayerState:
        if not isinstance(d, dict):
            d = {}
        def _int(key: str, default: int = 0, cap: int = 2**31 - 1) -> int:
            v = d.get(key, default)
            if isinstance(v, bool):  # bool is an int subclass; never a real counter
                return default
            if isinstance(v, float) and not math.isfinite(v):
                return default
            try:
                n = int(v)
            except (TypeError, ValueError, OverflowError):
                return default
            # Cap absurd stored values (corrupt/hand-edited state): a rev or
            # play counter of 10**5000 would bloat every token and row.
            return min(max(n, -cap), cap)
        def _float(key: str) -> float:
            v = d.get(key, 0.0)
            if isinstance(v, bool):
                return 0.0
            try:
                f = float(v)
            except (TypeError, ValueError, OverflowError):
                return 0.0
            # Cap at year 2100: a finite-but-absurd `since` (1e308) would
            # otherwise pin idle()/position maths forever.
            return min(f, 4_102_444_800.0) if math.isfinite(f) else 0.0
        def _str(key: str, cap: int = 1000) -> str:
            v = d.get(key, "")
            return v[:cap] if isinstance(v, str) else ""
        tracks: list[Track] = []
        seen_ids: set[str] = set()
        raw_tracks = d.get("tracks", [])
        if isinstance(raw_tracks, list):
            for t in raw_tracks[:2000]:  # a real queue is far smaller
                if not isinstance(t, dict):
                    continue
                vid, title, artist = t.get("v"), t.get("t"), t.get("a")
                if not (isinstance(vid, str) and vid and isinstance(title, str)
                        and isinstance(artist, str)):
                    continue
                vid = vid[:64]  # dedupe on the id as stored, not the raw one
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", vid):
                    continue  # ':'/space/etc: token could never match events
                if vid in seen_ids:  # queue invariant: one copy per song
                    continue
                dur = t.get("d")
                if isinstance(dur, bool) or not isinstance(dur, (int, float)) \
                        or not math.isfinite(dur) or dur < 0:
                    dur = None
                elif dur > 7 * 86400:  # no song is a week long
                    dur = 7 * 86400
                seen_ids.add(vid)
                tracks.append(Track(video_id=vid, title=title[:1000],
                                    artist=artist[:1000],
                                    duration=int(dur) if dur is not None else None))
        index = _int("index")
        index = min(max(index, 0), len(tracks) - 1) if tracks else 0
        raw_unshuffled = d.get("unshuffled", [])
        # pending/enqueued/unshuffled must name songs actually in the
        # queue: a stale or hand-edited id outside it would pin/truncate
        # around a song that isn't there and desync from the Echo.
        pending = _str("pending", cap=64)
        enqueued = _str("enqueued", cap=64)
        return cls(
            tracks=tracks,
            index=index,
            shuffle=d.get("shuffle") is True,
            loop=d.get("loop") is True,
            rev=max(_int("rev"), 0),
            offset_ms=max(_int("offset_ms", cap=7 * 86400 * 1000), 0),
            failures=max(_int("failures", cap=1000), 0),
            source=_str("source"),
            source_kind=_str("source_kind"),
            playing=d.get("playing") is True and bool(tracks),
            position_ms=max(_int("position_ms", cap=7 * 86400 * 1000), 0),
            # A future `since` (clock skew / corrupt state) would pin
            # idle()/position maths; clamp it to now.
            since=min(max(_float("since"), 0.0), time.time()),
            finished=d.get("finished") is True,
            plays=max(_int("plays"), 0),
            unshuffled=list(dict.fromkeys(
                v[:64] for v in raw_unshuffled[:2000]
                if isinstance(v, str) and v[:64] in seen_ids
            )) if isinstance(raw_unshuffled, list) else [],
            pending=pending if pending in seen_ids else "",
            enqueued=enqueued if enqueued in seen_ids else "",
        )
