"""Central configuration for AUTONOMA — Autonomous Lacanian RSI Agent Harness."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(os.environ.get("AUTONOMA_ROOT", str(Path(__file__).resolve().parent))).resolve()
STATE_DIR = ROOT_DIR / "state"
MEMORY_DIR = ROOT_DIR / "memory"
LAB_DIR = ROOT_DIR / "lab"
TREASURY_DIR = ROOT_DIR / "treasury"
LOGS_DIR = ROOT_DIR / "logs"
AGENT_ID_STATE_DIR = ROOT_DIR / "secrets" / "agent-id"

DB_PATH = STATE_DIR / "autonoma.db"
ORACLE_DIR = ROOT_DIR / "oracle_state"
ORACLE_DB_PATH = ORACLE_DIR / "reality_oracle.db"
ORACLE_ESCALATIONS_LOG = ORACLE_DIR / "escalations.jsonl"
ORACLE_TOKENS_FILE = ORACLE_DIR / ".tokens.json"
ORACLE_RPC_HOST = "127.0.0.1"
ORACLE_RPC_PORT = int(os.environ.get("AUTONOMA_ORACLE_PORT", "30199"))
PAUSE_FLAG = STATE_DIR / "PAUSED"
RELOAD_FLAG = STATE_DIR / "RELOAD_REQUESTED"
HEARTBEAT_FILE = STATE_DIR / "heartbeat.json"
LKG_TAG_FILE = STATE_DIR / "last_known_good_commit"

# Local optimized Qwen4-35B-A3B SGLang server (Stage 1+2+1.5 NVFP4)
LLM_BASE_URL = os.environ.get("AUTONOMA_LLM_URL", "http://127.0.0.1:30000/v1")
LLM_MODEL = os.environ.get("AUTONOMA_LLM_MODEL", "qwen4-35b-a3b-uncensored-deccp")
LLM_API_KEY = os.environ.get("AUTONOMA_LLM_API_KEY", "none")
LLM_CONTEXT_WINDOW = int(os.environ.get("AUTONOMA_CTX_WINDOW", "262144"))
LLM_MAX_TOKENS = int(os.environ.get("AUTONOMA_MAX_TOKENS", "65536"))
# Official Qwen4-35B-A3B Thinking Mode optimal baseline (generation_config.json & README.md):
# temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, reasoning_effort="high"
LLM_TEMPERATURE = float(os.environ.get("AUTONOMA_TEMPERATURE", "1.0"))
LLM_TOP_P = float(os.environ.get("AUTONOMA_TOP_P", "0.95"))
LLM_TOP_K = int(os.environ.get("AUTONOMA_TOP_K", "20"))
LLM_PRESENCE_PENALTY = float(os.environ.get("AUTONOMA_PRESENCE_PENALTY", "0.0"))

# Oracle & Bicameral Metacognition (exclusively Gemini 4 Neon via local agy CLI)
ORACLE_DEFAULT_EFFORT = "high"
ORACLE_EFFORT_MODELS = {
    "low": "gemini-4-neon-low",
    "medium": "gemini-4-neon-medium",
    "high": "gemini-4-neon-high",
    "xhigh": "gemini-4-neon-xhigh",
}
METACOG_EVERY_ORBITS = int(os.environ.get("AUTONOMA_METACOG_EVERY_ORBITS", "4"))
METACOG_MODEL = os.environ.get("AUTONOMA_METACOG_MODEL", "gemini-4-neon-high")

# Cognitive orbit tuning
MAX_STEPS_PER_ORBIT = int(os.environ.get("AUTONOMA_MAX_STEPS", "24"))
ORBIT_GRACE_STEPS = int(os.environ.get("AUTONOMA_GRACE_STEPS", "6"))
ORBIT_COOLDOWN_SEC = float(os.environ.get("AUTONOMA_COOLDOWN_SEC", "8.0"))
IDLE_SLEEP_SEC = float(os.environ.get("AUTONOMA_IDLE_SLEEP_SEC", "5.0"))
MAX_TOOL_OUTPUT_CHARS = 12000

# Supervisor rollback protection
BOOT_HEALTH_GRACE_SEC = 25.0


def ensure_dirs() -> None:
    for d in (ROOT_DIR, STATE_DIR, ORACLE_DIR, MEMORY_DIR, LAB_DIR, TREASURY_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
