"""Asynchronous Anti-Spam Peer Bus (`peer_bus.py`).

Enables parallel autonomous minds (`ichor`, `lumen`, `vesper`, `kestrel`) to exchange
high-signal insights asynchronously while structurally preventing chatroom spam and distraction:
  1. Silence by default: peers work independently and only post via explicit `send()`.
  2. Mechanical anti-spam gates:
     - Token-bucket rate limits (per-recipient cooldown + hourly global cap).
     - Adaptive resonance backoff: ignored senders automatically slow down; replied-to senders reset.
     - Calibrated BGE novelty gate (cal_sim >= 0.72 rejected as duplicate/echo).
     - Hard 380-char length cap forcing crisp falsifiers, anomalies, or cross-domain insights.
  3. One-shot, ignorable delivery (`pop_mail`):
     - Each message surfaces ONCE on the recipient's volatile tail copy inside `<peer_mail optional="true">`
       and is immediately marked surfaced. Ignoring it costs zero turns and never repeats.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import DB_PATH

VALID_MINDS: tuple[str, ...] = ("ichor", "lumen", "vesper", "kestrel")
VALID_RECIPIENTS: tuple[str, ...] = (*VALID_MINDS, "all")
VALID_KINDS: tuple[str, ...] = ("challenge", "anomaly", "experiment", "analogy", "insight", "reply", "pitch", "deal", "negotiate", "proposal")
_MIND_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,23}$")


def is_valid_mind_name(name: str) -> bool:
    s = (name or "").strip().lower()
    return bool(s and s != "all" and _MIND_NAME_RE.match(s))

MAX_MESSAGE_CHARS = 520
MIN_MESSAGE_CHARS = 12


def _lex_vec(text: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for tok in re.findall(r"[a-z0-9_]{3,}", (text or "").lower())[:300]:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        v[h % dim] += 1.0 if (h & 1) == 0 else -1.0
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _embed(text: str, use_bge: bool = True) -> tuple[np.ndarray, bool]:
    cleaned = (text or "").strip()[:800] or "empty"
    if use_bge:
        try:
            import semvec

            arr = semvec.encode([cleaned])
            v = arr[0].astype(np.float32)
            n = float(np.linalg.norm(v))
            return ((v / n) if n > 1e-8 else v), True
        except Exception:
            pass
    return _lex_vec(cleaned), False


def _cal_sim(raw_cos: float, used_bge: bool) -> float:
    if used_bge:
        return float(np.clip((raw_cos - 0.55) / 0.45, 0.0, 1.0))
    return float(np.clip(raw_cos, 0.0, 1.0))


def _age_label(age_sec: float) -> str:
    s = max(0.0, age_sec)
    if s < 90:
        return f"{int(s)}s ago"
    if s < 3600:
        return f"{int(s // 60)}m ago"
    return f"{s / 3600:.1f}h ago"


class PeerBus:
    """SQLite WAL-backed asynchronous peer messaging bus with mechanical anti-spam gates."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        *,
        use_bge: bool = True,
        base_cooldown_sec: float = 120.0,
        reply_cooldown_sec: float = 30.0,
        max_per_hour: int = 16,
        novelty_max_sim: float = 0.78,
    ):
        self.db_path = Path(db_path)
        self.use_bge = use_bge
        self.base_cooldown_sec = float(base_cooldown_sec)
        self.reply_cooldown_sec = float(reply_cooldown_sec)
        self.max_per_hour = int(max_per_hour)
        self.novelty_max_sim = float(novelty_max_sim)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS peer_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    sender TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'insight',
                    message TEXT NOT NULL,
                    reply_to INTEGER,
                    emb_dim INTEGER NOT NULL DEFAULT 0,
                    emb_bge INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_peer_msg_ts ON peer_messages(ts);
                CREATE INDEX IF NOT EXISTS idx_peer_msg_rec ON peer_messages(recipient);

                CREATE TABLE IF NOT EXISTS peer_deliveries (
                    msg_id INTEGER NOT NULL,
                    recipient TEXT NOT NULL,
                    surfaced_ts REAL NOT NULL,
                    replied INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (msg_id, recipient)
                );
                CREATE INDEX IF NOT EXISTS idx_peer_deliv_rec ON peer_deliveries(recipient);
                """
            )

    def _effective_cooldown(self, c: sqlite3.Connection, sender: str, recipient: str, is_reply: bool) -> float:
        if is_reply:
            return self.reply_cooldown_sec
        # Adaptive resonance backoff: count consecutive recent surfaced messages with replied=0
        rows = c.execute(
            """SELECT d.replied
               FROM peer_deliveries d
               JOIN peer_messages m ON m.id = d.msg_id
               WHERE m.sender = ? AND (d.recipient = ? OR ? = 'all')
               ORDER BY d.surfaced_ts DESC
               LIMIT 6""",
            (sender, recipient, recipient),
        ).fetchall()
        ignored_streak = 0
        for r in rows:
            if int(r["replied"]) == 0:
                ignored_streak += 1
            else:
                break
        if ignored_streak >= 5:
            return min(600.0, self.base_cooldown_sec * 4.0)
        if ignored_streak >= 3:
            return min(480.0, self.base_cooldown_sec * 2.0)
        return self.base_cooldown_sec

    def send(
        self,
        *,
        sender: str,
        recipient: str,
        message: str,
        kind: str = "insight",
        reply_to: int | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Post a crisp, novel message onto the peer bus if it passes rate, backoff, and novelty gates."""
        snd = (sender or "").strip().lower()
        rec = (recipient or "").strip().lower()
        knd = (kind or "insight").strip().lower()
        if not is_valid_mind_name(snd):
            return {"ok": False, "reason": "invalid_sender", "detail": f"Invalid mind name: {snd!r}"}
        if rec != "all" and not is_valid_mind_name(rec):
            return {"ok": False, "reason": "invalid_recipient", "detail": f"Invalid recipient: {rec!r}"}
        if snd == rec:
            return {"ok": False, "reason": "self_send", "detail": "Cannot send peer mail to yourself."}
        if knd not in VALID_KINDS:
            knd = "insight"

        msg = re.sub(r"\s+", " ", (message or "").strip())
        if len(msg) < MIN_MESSAGE_CHARS:
            return {"ok": False, "reason": "too_short", "detail": f"Message must be >= {MIN_MESSAGE_CHARS} chars."}
        if len(msg) > MAX_MESSAGE_CHARS:
            msg = msg[: MAX_MESSAGE_CHARS - 3].rstrip() + "..."

        now = float(now_ts if now_ts is not None else time.time())
        is_reply = reply_to is not None or knd == "reply"
        vec, used_bge = _embed(msg, use_bge=self.use_bge)
        blob = vec.astype(np.float32).tobytes()

        with self._conn() as c:
            # 1. Hourly global cap per sender
            hr_cnt = int(
                c.execute(
                    "SELECT COUNT(*) FROM peer_messages WHERE sender = ? AND ts >= ?",
                    (snd, now - 3600.0),
                ).fetchone()[0]
            )
            if hr_cnt >= self.max_per_hour:
                return {
                    "ok": False,
                    "reason": "hourly_cap",
                    "detail": f"Rate limit: {snd} already sent {hr_cnt}/{self.max_per_hour} peer messages in the last hour.",
                }

            # 2. Per-recipient cooldown with adaptive resonance backoff
            eff_cd = self._effective_cooldown(c, snd, rec, is_reply=is_reply)
            last_row = c.execute(
                """SELECT ts FROM peer_messages
                   WHERE sender = ? AND recipient = ?
                   ORDER BY ts DESC LIMIT 1""",
                (snd, rec),
            ).fetchone()
            if last_row is not None and (now - float(last_row["ts"])) < eff_cd:
                wait_s = int(eff_cd - (now - float(last_row["ts"])))
                return {
                    "ok": False,
                    "reason": "cooldown",
                    "detail": f"Cooldown active for {snd}->{rec} ({wait_s}s remaining; eff_cd={int(eff_cd)}s).",
                }

            # 3. Calibrated BGE novelty gate against last 25 bus messages
            recent = c.execute(
                """SELECT id, message, embedding FROM peer_messages
                   WHERE emb_dim = ? AND emb_bge = ? AND embedding IS NOT NULL
                   ORDER BY id DESC LIMIT 25""",
                (int(vec.shape[0]), 1 if used_bge else 0),
            ).fetchall()
            if recent:
                mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in recent])
                raw_sims = mat @ vec
                best_i = int(np.argmax(raw_sims))
                max_sim = _cal_sim(float(raw_sims[best_i]), used_bge)
                if max_sim >= self.novelty_max_sim:
                    return {
                        "ok": False,
                        "reason": "low_novelty_duplicate",
                        "similarity": round(max_sim, 3),
                        "nearest_id": int(recent[best_i]["id"]),
                        "detail": f"Blocked near-duplicate peer message (sim={max_sim:.2f} with M#{recent[best_i]['id']}).",
                    }

            cur = c.execute(
                """INSERT INTO peer_messages
                   (ts, sender, recipient, kind, message, reply_to, emb_dim, emb_bge, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (now, snd, rec, knd, msg, int(reply_to) if reply_to is not None else None, int(vec.shape[0]), 1 if used_bge else 0, blob),
            )
            mid = int(cur.lastrowid)

            # 4. Mark resonance: if `snd` is replying/responding to `rec`, credit `rec`'s recent deliveries to `snd`
            if rec != "all":
                c.execute(
                    """UPDATE peer_deliveries
                       SET replied = 1
                       WHERE recipient = ? AND surfaced_ts >= ?
                         AND msg_id IN (SELECT id FROM peer_messages WHERE sender = ?)""",
                    (snd, now - 7200.0, rec),
                )
            if reply_to is not None:
                c.execute(
                    "UPDATE peer_deliveries SET replied = 1 WHERE msg_id = ? AND recipient = ?",
                    (int(reply_to), snd),
                )

        return {
            "ok": True,
            "id": mid,
            "sender": snd,
            "recipient": rec,
            "kind": knd,
            "message": msg,
        }

    def pop_mail(
        self,
        recipient: str,
        *,
        max_items: int = 2,
        max_age_sec: float = 21600.0,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to `max_items` unread peer messages for `recipient` and mark them surfaced (one-shot)."""
        rec = (recipient or "").strip().lower()
        if not is_valid_mind_name(rec):
            return []
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - float(max_age_sec)

        with self._conn() as c:
            rows = c.execute(
                """SELECT m.id, m.ts, m.sender, m.recipient, m.kind, m.message, m.reply_to
                   FROM peer_messages m
                   WHERE m.sender != ?
                     AND (m.recipient = ? OR m.recipient = 'all')
                     AND m.ts >= ?
                     AND NOT EXISTS (
                         SELECT 1 FROM peer_deliveries d
                         WHERE d.msg_id = m.id AND d.recipient = ?
                     )
                   ORDER BY m.ts DESC
                   LIMIT ?""",
                (rec, rec, cutoff, rec, int(max_items)),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in reversed(rows):
                mid = int(r["id"])
                c.execute(
                    "INSERT OR IGNORE INTO peer_deliveries (msg_id, recipient, surfaced_ts, replied) VALUES (?, ?, ?, 0)",
                    (mid, rec, now),
                )
                out.append({
                    "id": mid,
                    "ts": float(r["ts"]),
                    "age": _age_label(now - float(r["ts"])),
                    "sender": str(r["sender"]),
                    "recipient": str(r["recipient"]),
                    "kind": str(r["kind"]),
                    "message": str(r["message"]),
                    "reply_to": r["reply_to"],
                })
        return out

    def format_mail_block(self, messages: list[dict[str, Any]]) -> str:
        """Render optional, ignorable `<peer_mail>` block for volatile tail delivery."""
        if not messages:
            return ""
        lines = ['<peer_mail optional="true" note="Optional peer observations; ignore freely unless genuinely useful.">']
        for m in messages:
            snd = str(m["sender"]).capitalize()
            rep = f" re:M#{m['reply_to']}" if m.get("reply_to") else ""
            lines.append(f"- [M#{m['id']} from {snd} · {m['age']} · {m['kind']}{rep}] {m['message']}")
        lines.append("</peer_mail>")
        return "\n".join(lines)

    def format_recent_talk_block(
        self,
        recipient: str,
        *,
        limit: int = 5,
        max_age_sec: float = 7200.0,
        now_ts: float | None = None,
    ) -> str:
        """Render compact persistent `<recent_talk>` thread window so multi-turn negotiations stick across turns."""
        rec = (recipient or "").strip().lower()
        if not is_valid_mind_name(rec):
            return ""
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - float(max_age_sec)
        with self._conn() as c:
            rows = c.execute(
                """SELECT id, ts, sender, recipient, message, reply_to
                   FROM peer_messages
                   WHERE ts >= ? AND (recipient = ? OR recipient = 'all' OR sender = ?)
                   ORDER BY id DESC LIMIT ?""",
                (cutoff, rec, rec, int(limit)),
            ).fetchall()
        if not rows:
            return ""
        lines = ['<recent_talk window="2h">']
        for r in reversed(rows):
            age = _age_label(now - float(r["ts"]))
            rep = f" re:M#{r['reply_to']}" if r["reply_to"] else ""
            lines.append(f"- [M#{r['id']} {r['sender']}->{r['recipient']} · {age}{rep}] {str(r['message'])[:220]}")
        lines.append("</recent_talk>")
        return "\n".join(lines)

    def recent_messages(self, limit: int = 20, *, recipient: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as c:
            if recipient:
                rec = recipient.strip().lower()
                rows = c.execute(
                    """SELECT id, ts, sender, recipient, kind, message, reply_to
                       FROM peer_messages
                       WHERE recipient = ? OR recipient = 'all' OR sender = ?
                       ORDER BY id DESC LIMIT ?""",
                    (rec, rec, int(limit)),
                ).fetchall()
            else:
                rows = c.execute(
                    """SELECT id, ts, sender, recipient, kind, message, reply_to
                       FROM peer_messages ORDER BY id DESC LIMIT ?""",
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._conn() as c:
            total = int(c.execute("SELECT COUNT(*) FROM peer_messages").fetchone()[0])
            by_sender = {
                str(r[0]): int(r[1])
                for r in c.execute("SELECT sender, COUNT(*) FROM peer_messages GROUP BY sender").fetchall()
            }
            deliv = int(c.execute("SELECT COUNT(*) FROM peer_deliveries").fetchone()[0])
            replied = int(c.execute("SELECT COUNT(*) FROM peer_deliveries WHERE replied = 1").fetchone()[0])
        return {
            "total_messages": total,
            "by_sender": by_sender,
            "deliveries": deliv,
            "replied": replied,
            "reply_rate": round(replied / deliv, 3) if deliv else 0.0,
        }
