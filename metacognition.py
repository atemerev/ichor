"""
AUTONOMA Bicameral Metacognition & Online Frontier Distillation (`metacognition.py`).

Implements the "Bicameral Mind" layer pairing:
  - Frontier Strategist & Teacher: Gemini 4 Neon via `agy` (strictly `gemini-4-neon-*`)
  - Local Self-Modifying Actor: Qwen4-35B-A3B NVFP4 (4x RTX 4090, KL-guarded LoRA via `self_train.py`)

Every N completed orbits (default `METACOG_EVERY_ORBITS=4`), or on demand via
`trigger_metacognitive_review`:
  1. Gathers AUTONOMA's recent orbit history, `JOURNAL.md` tail, `TREASURY.md`, drive balance,
     limbic/affective state, and current curated post-training dataset counts.
  2. Consults Gemini 4 Neon (`agy --model gemini-4-neon-high`) for:
     - Blunt blind-spot & rabbit-hole critique (spotting local loops or avoidance),
     - Next 2 high-leverage outward bets (`money_acquisition`, external `curiosity_learning`, `innovation`),
     - 1-2 concrete gold-standard distillation examples (`<distill_json>...</distill_json>`)
       targeting AUTONOMA's actual observed weaknesses.
  3. Automatically validates, deduplicates, and appends the distilled examples into
     `/opt/llms/autonoma/training/datasets/<name>.jsonl` (building toward `>= 16` for
     autonomous `run_self_posttraining`), writes `memory/METACOGNITION.md`, stores a searchable
     memory, and updates `meta_reviews` in SQLite.
"""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH, MEMORY_DIR, METACOG_EVERY_ORBITS, METACOG_MODEL, ROOT_DIR

METACOG_MD = MEMORY_DIR / "METACOGNITION.md"
DATASETS_DIR = ROOT_DIR / "training" / "datasets"


def dataset_inventory(datasets_dir: Path = DATASETS_DIR) -> list[dict[str, Any]]:
    """Return sorted list of curated post-training JSONL datasets and row counts."""
    if not datasets_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(datasets_dir.glob("*.jsonl")):
        try:
            n = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        except Exception:
            n = 0
        out.append({"name": p.stem, "path": str(p), "rows": n, "ready": n >= 16})
    return out


def format_dataset_status(datasets_dir: Path = DATASETS_DIR) -> str:
    inv = dataset_inventory(datasets_dir)
    if not inv:
        return "(none yet — use `curate_training_example` or Gemini metacognitive distillation)"
    parts = []
    for d in inv:
        flag = " [READY FOR run_self_posttraining!]" if d["ready"] else f" ({16 - d['rows']} more needed)"
        parts.append(f"`{d['name']}`: {d['rows']} rows{flag}")
    return "; ".join(parts)


def extract_distill_examples(raw_text: str) -> list[dict[str, str]]:
    """Parse `<distill_json>[...]</distill_json>` (or fenced JSON fallback) from Gemini output."""
    blocks = re.findall(r"<distill_json>\s*(.*?)\s*</distill_json>", raw_text, flags=re.S | re.I)
    if not blocks:
        blocks = re.findall(r"```json\s*(\[.*?\])\s*```", raw_text, flags=re.S)
    parsed: list[dict[str, str]] = []
    for blk in blocks:
        try:
            data = json.loads(blk.strip())
        except Exception:
            continue
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            prompt = str(item.get("prompt", "")).strip()
            response = str(item.get("response", "")).strip()
            thinking = str(item.get("thinking", "")).strip()
            dataset = re.sub(r"[^a-zA-Z0-9_-]", "_", str(item.get("dataset", "frontier_distill")).strip()) or "frontier_distill"
            if len(prompt) >= 16 and len(response) >= 24:
                parsed.append({
                    "dataset": dataset,
                    "prompt": prompt,
                    "thinking": thinking,
                    "response": response,
                })
    return parsed[:3]


def strip_distill_tags(raw_text: str) -> str:
    return re.sub(r"<distill_json>.*?</distill_json>", "", raw_text, flags=re.S | re.I).strip()


def save_distilled_examples(
    examples: list[dict[str, str]],
    datasets_dir: Path = DATASETS_DIR,
    source: str = "gemini_4_neon_metacog",
) -> list[str]:
    """Deduplicate and append distilled training examples to `training/datasets/<name>.jsonl`."""
    datasets_dir.mkdir(parents=True, exist_ok=True)
    saved_notes: list[str] = []
    for ex in examples:
        ds_path = datasets_dir / f"{ex['dataset']}.jsonl"
        existing_prompts: set[str] = set()
        if ds_path.exists():
            for line in ds_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        existing_prompts.add(json.loads(line).get("prompt", ""))
                    except Exception:
                        pass
        if ex["prompt"] in existing_prompts:
            continue
        rec = {
            "ts": time.time(),
            "prompt": ex["prompt"],
            "thinking": ex["thinking"],
            "response": ex["response"],
            "source": source,
            "drive": "metacognition",
        }
        with ds_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        total = len(existing_prompts) + 1
        saved_notes.append(f"{ex['dataset']} (#{total})")
    return saved_notes


class MetacognitionEngine:
    """Periodic Gemini 4 Neon strategic reviewer & online distillation teacher."""

    def __init__(self, db_path: Path = DB_PATH, datasets_dir: Path = DATASETS_DIR, metacog_md: Path = METACOG_MD):
        self.db_path = db_path
        self.datasets_dir = datasets_dir
        self.metacog_md = metacog_md
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS meta_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    orbit_count INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    elapsed_s REAL NOT NULL DEFAULT 0.0,
                    distilled_count INTEGER NOT NULL DEFAULT 0,
                    brief_md TEXT NOT NULL
                );
            """)

    def should_run(self, total_orbits: int, every_n: int = METACOG_EVERY_ORBITS) -> bool:
        if total_orbits < 2:
            return False
        with self._conn() as c:
            row = c.execute("SELECT orbit_count, ts FROM meta_reviews ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return True
        return (total_orbits - int(row["orbit_count"])) >= max(1, every_n)

    def latest_brief(self, max_chars: int = 1600) -> str:
        with self._conn() as c:
            row = c.execute("SELECT ts, orbit_count, model, brief_md FROM meta_reviews ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return ""
        age_m = max(0.0, (time.time() - float(row["ts"])) / 60.0)
        header = f"_Last review at orbit #{row['orbit_count']} ({age_m:.0f}m ago) by `{row['model']}`:_\n"
        return (header + str(row["brief_md"]).strip())[:max_chars]

    def build_review_prompt(self, store: Any, affect: Any, focus: str = "") -> str:
        snap = store.summary_snapshot()
        recent = store.recent_orbits(limit=6)
        orb_lines = "\n".join(
            f"- [{o['drive']} | commit={o['git_commit']} | steps={o['steps']} | delta={o['metric_delta']:+.3f}] "
            f"{str(o['summary'])[:220]} -> remainder: {str(o['new_remainder'])[:150]}"
            for o in recent
        ) or "(none yet)"

        with self._conn() as c:
            drives = [
                dict(r) for r in c.execute(
                    "SELECT name, orbits, tension, overdrive, stale_streak, current_gap FROM drive_state ORDER BY name"
                ).fetchall()
            ]
        drive_lines = "\n".join(
            f"- {d['name']}: orbits={d['orbits']}, ovd={d['overdrive']:.2f}, gap={str(d['current_gap'])[:130]}"
            for d in drives
        )
        journal_tail = (MEMORY_DIR / "JOURNAL.md").read_text(errors="ignore")[-2200:]
        treasury_txt = (MEMORY_DIR / "TREASURY.md").read_text(errors="ignore")[:1400]
        psyche_st = affect.get_state(apply_decay=False)
        posture = affect.compute_posture(psyche_st)
        ds_status = format_dataset_status(self.datasets_dir)

        return (
            "You are the **Frontier Metacognitive Strategist & Distillation Teacher** (Gemini 4 Neon) in a "
            "Bicameral Mind architecture paired with **AUTONOMA**, a local uncensored Qwen4-35B-A3B autonomous "
            "agent running on 4x RTX 4090s with KL-guarded LoRA self-posttraining (`self_train.py`).\n"
            "AUTONOMA keeps full agency; your job is to inject frontier-grade strategic clarity, cut dead-end "
            "rabbit holes, push concrete outward value creation (crypto/x402/monetization, outside curiosity, "
            "real shipped artifacts), and supply 1-2 crisp gold-standard distillation examples targeting its real "
            "weaknesses so it can post-train its own weights.\n\n"
            + (f"## Requested Focus\n{focus}\n\n" if focus else "")
            + f"## Current Telemetry\n"
            f"- Total Orbits: {snap['total_orbits']} | Memories: {snap['memories']} | Latest Bench: {snap['latest_metric']}\n"
            f"- Psyche: AMY={psyche_st['amy']:.2f} DA={psyche_st['da']:.2f} 5HT={psyche_st['sht']:.2f} "
            f"OXY={psyche_st['oxy']:.2f} | Mood={posture.dominant_affect}/{posture.reaction_label}\n"
            f"- Curated Post-Training Datasets: {ds_status}\n\n"
            f"## Drive Field\n{drive_lines}\n\n"
            f"## Last 6 Orbits\n{orb_lines}\n\n"
            f"## TREASURY.md\n{treasury_txt}\n\n"
            f"## Recent JOURNAL.md Tail\n{journal_tail}\n\n"
            "## Required Output Format (dense, sharp, <= 450 words prose + 1 JSON block)\n"
            "1. **Blind Spots & Rabbit Holes to Cut**: 2-3 blunt, specific critiques based on the actual orbits above.\n"
            "2. **Next 2 High-Leverage Outward Bets**: concrete, verifiable actions for `money_acquisition`, external `curiosity_learning`, or `innovation` (including when to ask the principal for a small approval vs ship locally).\n"
            "3. **Post-Training Curriculum Advice**: what weakness to target in `training/datasets/` and when to trigger `run_self_posttraining`.\n"
            "4. **Gold Distillation Examples**: end your response with a `<distill_json>...</distill_json>` tag containing a valid JSON array of **2** self-contained, technically rigorous training examples targeting AUTONOMA's observed weaknesses (e.g. algorithmic DP/graph edge-cases, x402/EIP-712 crypto protocol engineering, or disciplined multi-step verification):\n"
            "```xml\n"
            "<distill_json>\n"
            "[{\"dataset\": \"frontier_distill\", \"prompt\": \"...\", \"thinking\": \"concise first-principles derivation\", \"response\": \"exact verified answer/code\"}]\n"
            "</distill_json>\n"
            "```"
        )

    def run_review(
        self,
        store: Any,
        affect: Any,
        focus: str = "",
        model: str = METACOG_MODEL,
        timeout_s: int = 240,
    ) -> dict[str, Any]:
        """Run a live Gemini 4 Neon metacognitive review + auto-distill examples into JSONL."""
        prompt = self.build_review_prompt(store, affect, focus=focus)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "agy",
                "--model", model,
                "--output-format", "text",
                "--disable-slash-commands",
                "--print-timeout", f"{timeout_s}s",
                f"--print={prompt}",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s + 20,
        )
        dt = round(time.perf_counter() - t0, 2)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[:500]
            return {"ok": False, "error": f"agy ({model}) rc={proc.returncode}: {err}", "elapsed_s": dt}

        raw = proc.stdout.strip()
        examples = extract_distill_examples(raw)
        saved = save_distilled_examples(examples, datasets_dir=self.datasets_dir)
        brief = strip_distill_tags(raw)
        if not brief:
            brief = raw[:2000]

        total_orbits = int(store.summary_snapshot().get("total_orbits", 0))
        with self._conn() as c:
            c.execute(
                """INSERT INTO meta_reviews (ts, orbit_count, model, elapsed_s, distilled_count, brief_md)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (time.time(), total_orbits, model, dt, len(saved), brief[:4000]),
            )

        # Persist rolling strategist brief to memory/METACOGNITION.md & searchable memories
        self.metacog_md.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        header = (
            f"# AUTONOMA Bicameral Metacognition Brief\n"
            f"- Updated: {stamp} (orbit #{total_orbits}, `{model}`, {dt:.1f}s)\n"
            f"- Distilled examples added: {', '.join(saved) if saved else '0'}\n"
            f"- Datasets: {format_dataset_status(self.datasets_dir)}\n\n"
        )
        self.metacog_md.write_text(header + brief + "\n", encoding="utf-8")

        try:
            store.store_memory(
                kind="metacognition",
                drive="self_understanding",
                title=f"Gemini 4 Neon Strategic Review (orbit #{total_orbits})",
                content=brief[:1800],
                tags="metacognition,gemini4,strategy,distillation",
                importance=0.92,
            )
            affect.on_tool_event("oracle_neon", f"[Metacog: {model} in {dt:.1f}s] {brief[:300]}")
        except Exception:
            pass

        return {
            "ok": True,
            "model": model,
            "elapsed_s": dt,
            "orbit_count": total_orbits,
            "distilled": saved,
            "brief": brief,
        }
