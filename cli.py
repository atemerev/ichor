#!/usr/bin/env python3
"""
Principal Control Plane CLI (`ichor`, legacy alias `autonoma`) for ICHOR.

Usage:
  ichor status                 Show live heartbeat, drives, inbox/outbox, approvals, metrics
  ichor send "message" [-p 1]  Drop an async message into the agent's inbox
  ichor outbox [--all]         Read replies the agent sent at its own leisure
  ichor drives                 Inspect Lacanian drive tension, overdrive, orbits & objet a gaps
  ichor bench [--suite full]   Run self-benchmark right now and log to metrics ledger
  ichor logs [-f] [-n 40]      Tail live daemon/orbit logs
  ichor approvals              List pending/decided principal approval tickets
  ichor approve <id> [note]    Acknowledge & approve a restricted wallet/spend request
  ichor reject <id> [note]     Reject an approval request
  ichor pause | resume         Pause or resume autonomous orbiting
  ichor rollback               Manually roll back harness to last-known-good git commit
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/opt/llms/autonoma")
from affect import AffectEngine
from config import HEARTBEAT_FILE, LKG_TAG_FILE, LOGS_DIR, PAUSE_FLAG, ROOT_DIR, STATE_DIR
from drives import LacanianDriveEngine
from epistemic_lab import EpistemicLab
from memory import MemoryStore
from metabolism import MetabolismEngine
from sandbox import self_check as sandbox_self_check
from tools import get_git_commit


def _fmt_ts(ts: float) -> str:
    if not ts:
        return "never"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def cmd_status(_args) -> None:
    store = MemoryStore()
    affect = AffectEngine(db_path=store.db_path)
    metab = MetabolismEngine(db_path=store.db_path)
    engine = LacanianDriveEngine(store, affect=affect, metabolism=metab)
    mst = metab.get_state(refresh_chain=False)
    snap = store.summary_snapshot()
    hb = json.loads(HEARTBEAT_FILE.read_text()) if HEARTBEAT_FILE.exists() else {}
    hb_age = f"{time.time() - hb['ts']:.0f}s ago" if hb.get("ts") else "no heartbeat"
    ast = affect.get_state(apply_decay=True)
    post = affect.compute_posture(ast)

    print(f"=== ICHOR STATUS (commit={get_git_commit()}) ===")
    print(f"  Paused          : {PAUSE_FLAG.exists()}")
    print(f"  Heartbeat       : {hb.get('status', 'offline')} | drive={hb.get('drive','-')} | step={hb.get('step',0)} ({hb_age})")
    print(f"  Total Orbits    : {snap['total_orbits']} | Memories: {snap['memories']}")
    print(f"  Inbox Pending   : {snap['inbox_pending']} | Outbox Unread: {snap['outbox_unread']} | Approvals Pending: {snap['approvals_pending']}")
    if snap["latest_metric"]:
        m = snap["latest_metric"]
        print(f"  Latest Bench    : score={m['overall_score']:.3f} ({m['suite']} @ {m['git_commit']}, {_fmt_ts(m['ts'])})")
    blend_str = " · ".join(f"{n}({w:.2f})" for n, w, _ in post.polyphonic_blend)
    print(f"\n--- Inner Psyche & Limbic State ---")
    print(f"  DA={ast['da']:.2f} NE={ast['ne']:.2f} 5HT={ast['sht']:.2f} AMY={ast['amy']:.2f} OPI={ast['opi']:.2f} OXY={ast['oxy']:.2f} | Val={post.valence:+.2f} Aro={post.arousal:.2f}")
    print(f"  Polyphonic Blend: {blend_str}")
    print(f"  Reaction={post.reaction_label} | T={post.temperature:.2f} top_p={post.top_p} top_k={post.top_k} pres={post.presence_penalty} effort={post.reasoning_effort}")
    print("\n--- Metabolic Treasury & Compute Rent (Base Mainnet) ---")
    addr_short = f"{mst['address'][:8]}...{mst['address'][-4:]}" if mst.get("address") else "none"
    print(f"  EOA={addr_short} | Live={mst['usdc_base']:.2f} USDC + {mst['eth_base']:.5f} ETH | Earned=+${mst['net_earned_usd']:.2f}")
    print(f"  Burn=${mst['cumulative_burn_usd']:.3f} ({mst['cumulative_kwh']:.2f} kWh) | Rate=~${mst['ema_daily_burn_usd']:.2f}/d | Runway={mst['runway_days']:.1f}d ({mst['regime']})")
    print("\n--- Lacanian Drive Field ---")
    nxt = engine.select_next_orbit(mutate_affect=False)
    for d in nxt["field_snapshot"]:
        mark = " <-- NEXT" if d["drive"] == nxt["drive"] else ""
        print(f"  {d['drive']:20s} pull={d['pull']:.3f}  orbits={d['orbits']:3d}  overdrive={d['overdrive']:.2f}{mark}")


def cmd_affect(_args) -> None:
    affect = AffectEngine()
    print(affect.format_somatic_block())
    print("\n--- Recent Limbic Events ---")
    for h in affect.recent_history(limit=12):
        fb = " [FLASHBULB]" if h.get("flashbulb") else ""
        print(f"  {_fmt_ts(h['ts'])} | AMY={h['amygdala']:.2f} val={h['valence']:+.2f} | {h['blend']} -> {h['reaction']} | {h['trigger']}{fb}")


def _require_host_cli(cmd_name: str, hint: str = "") -> None:
    """Prevent sandboxed minds from invoking host-only principal control commands."""
    import os as _os

    if _os.environ.get("AUTONOMA_IN_SANDBOX") == "1":
        msg = (
            f"[BLOCKED] `ichor {cmd_name}` is a host-only principal control command "
            "and cannot be invoked from inside the sandbox."
        )
        if hint:
            msg += f" {hint}"
        print(msg, file=sys.stderr)
        sys.exit(1)


def cmd_send(args) -> None:
    _require_host_cli("send", hint="Use `ichor reply \"<msg>\"` to message the principal.")
    store = MemoryStore()
    msg = " ".join(args.message).strip()
    if not msg:
        print("Empty message.", file=sys.stderr)
        sys.exit(1)
    mid = store.add_inbox(msg, sender="principal", priority=args.priority)
    print(f"Queued in AUTONOMA inbox as #{mid} (priority={args.priority}). Agent will process asynchronously alongside its drives.")


def cmd_outbox(args) -> None:
    store = MemoryStore()
    rows = store.list_outbox(unread_only=not args.all, limit=25)
    if not rows:
        print("No unread messages in outbox." if not args.all else "Outbox is empty.")
        return
    ids = []
    for r in rows:
        ids.append(r["id"])
        tag = "UNREAD" if not r["read_by_principal"] else "read"
        rep = f" (reply to inbox #{r['in_reply_to']})" if r["in_reply_to"] else ""
        print(f"\n[Outbox #{r['id']} | {tag} | {_fmt_ts(r['ts'])}{rep}] {r['subject']}")
        print("-" * 72)
        print(r["message"])
    if not args.no_mark:
        store.mark_outbox_read(ids)


def cmd_drives(_args) -> None:
    store = MemoryStore()
    engine = LacanianDriveEngine(store)
    for st in engine.get_all_states():
        print(f"\n[{st['name']}] orbits={st['orbits']} tension={st['tension']:.2f} overdrive={st['overdrive']:.2f} stale={st['stale_streak']} last={_fmt_ts(st['last_orbit_ts'])}")
        print(f"  objet a     : {st['objet_a']}")
        print(f"  current_gap : {st['current_gap']}")


def cmd_approvals(args) -> None:
    store = MemoryStore()
    rows = store.list_approvals(status=None if args.all else "pending")
    if not rows:
        print("No pending approval tickets.")
        return
    for r in rows:
        print(f"\n[Approval #{r['id']} | {r['status'].upper()} | scope={r['scope']} | {_fmt_ts(r['ts'])}] {r['title']}")
        print(f"  Rationale : {r['rationale']}")
        print(f"  Details   : {r['details_json']}")
        if r["principal_note"]:
            print(f"  Note      : {r['principal_note']}")


def cmd_decide(args, decision: str) -> None:
    _require_host_cli(decision)
    store = MemoryStore()
    note = " ".join(args.note).strip()
    ok = store.decide_approval(args.id, decision, note)
    if not ok:
        print(f"Approval #{args.id} not found or already decided.", file=sys.stderr)
        sys.exit(1)
    store.add_inbox(
        f"[APPROVAL {decision.upper()}] Ticket #{args.id} was {decision} by principal. Note: {note or '(none)'}",
        sender="principal",
        priority=1.1,
    )
    print(f"Approval #{args.id} marked {decision} and notified agent inbox.")


def cmd_logs(args) -> None:
    log_file = LOGS_DIR / "daemon_stdout.log"
    if not log_file.exists():
        print("No daemon log yet.")
        return
    if args.follow:
        subprocess.run(["tail", "-n", str(args.lines), "-f", str(log_file)])
    else:
        subprocess.run(["tail", "-n", str(args.lines), str(log_file)])


def cmd_bench(args) -> None:
    subprocess.run(
        ["/opt/llms/qwen4-venv/bin/python", str(ROOT_DIR / "benchmarks/self_bench.py"), "--suite", args.suite],
        cwd=str(ROOT_DIR),
    )


def cmd_pause(_args) -> None:
    _require_host_cli("pause")
    PAUSE_FLAG.write_text(f"paused at {_fmt_ts(time.time())}\n")
    print("AUTONOMA paused (current orbit will finish cleanly, then hold).")


def cmd_resume(_args) -> None:
    _require_host_cli("resume")
    PAUSE_FLAG.unlink(missing_ok=True)
    print("AUTONOMA resumed.")


def cmd_inbox(args) -> None:
    store = MemoryStore()
    rows = store.list_inbox(status=None if args.all else "pending", limit=20)
    if not rows:
        print("Inbox empty.")
        return
    for r in rows:
        print(f"[Inbox #{r['id']} | {r['status']} | {_fmt_ts(r['ts'])} | from={r['sender']}]\n{r['message']}\n---")


def cmd_reply(args) -> None:
    store = MemoryStore()
    msg = " ".join(args.message).strip()
    in_reply_to = args.in_reply_to
    if in_reply_to is None:
        pending = store.list_inbox(status="pending", limit=1)
        if pending:
            in_reply_to = pending[0]["id"]
    oid = store.send_outbox(message=msg, subject=args.subject or "", in_reply_to=in_reply_to)
    print(f"Sent outbox #{oid} (in_reply_to={in_reply_to}).")


def cmd_rollback(_args) -> None:
    _require_host_cli("rollback")
    if not LKG_TAG_FILE.exists():
        print("No last_known_good_commit recorded yet.", file=sys.stderr)
        sys.exit(1)
    lkg = LKG_TAG_FILE.read_text().strip()
    subprocess.run(["git", "reset", "--hard", lkg], cwd=str(ROOT_DIR), check=True)
    print(f"Rolled back /opt/llms/autonoma to {lkg}. Restarting service...")
    subprocess.run(["systemctl", "--user", "restart", "autonoma.service"], check=False)


def cmd_conjecture(args) -> None:
    lab = EpistemicLab()
    if args.action == "propose":
        res = lab.propose_conjecture(
            domain=args.domain,
            question=args.question,
            hypothesis=args.hypothesis,
            prediction=args.prediction,
            test_plan=args.test_plan,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.action == "resolve":
        res = lab.resolve_conjecture(
            args.id,
            observed=args.observed,
            verdict=args.verdict,
            insight=args.insight,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        rows = lab.list_conjectures(status=None if args.all else "open", limit=args.limit)
        if not rows:
            print("No conjectures found.")
            return
        for r in rows:
            tag = f"{r['status']}" + (f"/{r['verdict']} surp={r['surprise_score']:.2f}" if r["status"] == "resolved" else "")
            print(f"[C#{r['id']} | {r['domain']} | {tag}] {r['question']}")
            print(f"  Hypothesis : {r['hypothesis']}")
            print(f"  Prediction : {r['prediction']}")
            if r["observed"]:
                print(f"  Observed   : {r['observed']}")
            if r["insight"]:
                print(f"  Insight    : {r['insight']}")


def cmd_discover(args) -> None:
    lab = EpistemicLab()
    res = lab.record_discovery(
        domain=args.domain,
        title=args.title,
        summary=args.summary,
        mechanism=args.mechanism,
        artifact_path=args.artifact,
        surprise_score=args.surprise,
        conjecture_id=args.conjecture_id,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_archive(args) -> None:
    lab = EpistemicLab()
    rows = lab.list_archive(limit=args.limit, sort_by="recent" if args.recent else "qd_score")
    st = lab.stats()
    print(f"=== QUALITY-DIVERSITY DISCOVERY ARCHIVE ({lab.summary_line()} | mean_nov={st['mean_novelty']}) ===")
    if not rows:
        print("Archive empty — log genuine discoveries via `ichor discover`.")
        return
    for r in rows:
        print(
            f"\n[D#{r['id']} | {r['domain']} | qd={r['qd_score']:.2f} nov={r['novelty_score']:.2f} surp={r['surprise_score']:.2f}] {r['title']}"
        )
        print(f"  Summary   : {r['summary']}")
        if r["mechanism"]:
            print(f"  Mechanism : {r['mechanism']}")
        if r["artifact_path"]:
            print(f"  Artifact  : {r['artifact_path']}")


def cmd_salon(args) -> None:
    from salon import run_salon

    res = run_salon(
        " ".join(args.topic),
        peers=[p.strip() for p in args.peers.split(",") if p.strip()],
        rounds=args.rounds,
        context=args.context,
        save=not args.no_save,
    )
    for entry in res["transcript"]:
        print(f"\n=== {entry['peer']} ({entry['role']}, R{entry['round']}) ===")
        print(entry["content"])
    if res["saved_path"]:
        print(f"\n[Saved salon transcript -> {res['saved_path']} ({res['elapsed_s']}s)]")


def cmd_sandbox_check(_args) -> None:
    res = sandbox_self_check()
    print(json.dumps(res, indent=2))
    if not res.get("ok"):
        sys.exit(1)


def cmd_curate_sovereignty(args) -> None:
    from training.epistemic_sovereignty import curate_sovereignty_datasets

    res = curate_sovereignty_datasets(include_seeds=not args.no_seeds)
    print(json.dumps(res, indent=2))


def cmd_train(args) -> None:
    training_paused = STATE_DIR / "TRAINING_PAUSED"
    if training_paused.exists():
        print("Training is paused (state/TRAINING_PAUSED exists).", file=sys.stderr)
        sys.exit(1)
    ds = Path(args.dataset)
    resolved = (ROOT_DIR / ds).resolve() if not ds.is_absolute() else ds.resolve()
    if not resolved.exists():
        print(f"Dataset not found: {resolved}", file=sys.stderr)
        sys.exit(1)
    req: dict = {
        "dataset": str(resolved),
        "mode": args.mode,
        "tag": args.tag or f"{args.mode}_{int(time.time())}",
        "requested_at": time.time(),
    }
    for k in ("epochs", "lr", "lora_r", "beta", "alpha", "neg_scale", "max_kl"):
        v = getattr(args, k, None)
        if v is not None:
            req[k] = v
    req_path = STATE_DIR / "train_request.json"
    req_path.write_text(json.dumps(req, indent=2), encoding="utf-8")
    print(f"Queued host self_train.py request -> {req_path} (mode={req['mode']}, tag={req['tag']}, dataset={resolved})")


def cmd_say(args) -> None:
    import os
    from peer_bus import PeerBus

    sender = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    bus = PeerBus(use_bge=True)
    words = list(args.message or [])
    rec = (args.to_flag or args.to or "").strip().lower()
    if rec == "to" and words:
        rec = words.pop(0).strip().lower()
    msg = " ".join(words).strip()
    res = bus.send(
        sender=sender,
        recipient=rec,
        kind="reply" if args.reply_to is not None else "insight",
        message=msg,
        reply_to=args.reply_to,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)


def cmd_pay(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    sender = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    res = ro.transfer_value(
        sender=sender,
        recipient=args.to,
        amount=args.amount,
        currency=args.currency,
        note=" ".join(args.note).strip() if args.note else "",
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)


def cmd_bet(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "post":
        if args.above is not None:
            direction, thr = "above", args.above
        elif args.below is not None:
            direction, thr = "below", args.below
        else:
            print(json.dumps({"ok": False, "error": "Specify --above <val> or --below <val>"}))
            sys.exit(1)
        res = ro.post_bet(
            maker=mind,
            market_ref=args.market,
            direction=direction,
            threshold=thr,
            stake_cr=args.stake,
            horizon_min=args.minutes,
            venue=args.venue,
            description=args.desc,
        )
    elif args.action == "take":
        res = ro.take_bet(taker=mind, bet_id=args.id)
    elif args.action == "settle":
        res = ro.settle_due_bets()
    else:
        res = ro.list_bets(status=None if args.all else "open", limit=args.limit)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if isinstance(res, dict) and not res.get("ok", True):
        sys.exit(1)


def cmd_peer_send(args) -> None:
    import os
    from peer_bus import PeerBus

    sender = (args.sender or os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    bus = PeerBus()
    res = bus.send(
        sender=sender,
        recipient=args.to,
        kind=args.kind,
        message=" ".join(args.message),
        reply_to=args.reply_to,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)


def cmd_peer_log(args) -> None:
    import os
    from peer_bus import PeerBus

    bus = PeerBus(use_bge=False)
    st = bus.stats()
    print(f"=== PEER BUS ({st['total_messages']} msgs | deliveries={st['deliveries']} | reply_rate={st['reply_rate']}) ===")
    rec = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower() if getattr(args, "mine", False) else None
    rows = bus.recent_messages(limit=args.limit, recipient=rec)
    if not rows:
        print("No peer messages yet.")
        return
    for r in rows:
        rep = f" re:M#{r['reply_to']}" if r.get("reply_to") else ""
        print(f"[M#{r['id']} | {_fmt_ts(r['ts'])} | {r['sender']}->{r['recipient']} | {r['kind']}{rep}] {r['message']}")


def cmd_peer_status(_args) -> None:
    from peer_bus import PeerBus
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle

    bus = PeerBus(use_bge=False)
    evo = PeerEvolution()
    ro = RealityOracle()
    st = bus.stats()
    alive = evo.list_alive()
    dead_cnt = len(evo.list_graveyard(limit=100))
    print(
        f"=== PEER ECOLOGY (paused={(STATE_DIR / 'PEERS_PAUSED').exists()} | "
        f"disabled={(STATE_DIR / 'PEERS_DISABLED').exists()} | alive={len(alive)} | graveyard={dead_cnt}) ==="
    )
    print(f"Bus stats: {json.dumps(st)}")
    anchor = evo.ensure_anchor_lineage()
    anchor_name = str(anchor["mind_name"])
    minds = [(anchor_name, anchor)] + [(a["mind_name"], a) for a in alive]
    for mind, meta in minds:
        hb_path = HEARTBEAT_FILE if mind == anchor_name else (STATE_DIR / "peers" / mind / "heartbeat.json")
        econ = ro.get_economy(mind)
        tag = f"Gen-{meta['generation']} {meta['role']}" if meta else "Anchor"
        if hb_path.exists():
            try:
                hb = json.loads(hb_path.read_text(encoding="utf-8"))
                age = max(0.0, time.time() - float(hb.get("ts", 0)))
                print(
                    f"  {mind:10s} ({tag:24s}): {hb.get('status'):12s} | step={hb.get('step'):<4} | "
                    f"cr={econ['credits']:5.1f} | tok={hb.get('est_tok')} | {age:.0f}s ago"
                )
                continue
            except Exception:
                pass
        print(f"  {mind:10s} ({tag:24s}): offline | cr={econ['credits']:5.1f}")


def cmd_genealogy(args) -> None:
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle

    evo = PeerEvolution()
    ro = RealityOracle()
    print("=== LIVING LINEAGES ===")
    for a in evo.list_alive():
        fit = evo.compute_fitness(a["mind_name"], ro)
        g = a.get("genome") or {}
        ph = g.get("substrate_phenotype") or {}
        mut = f" | mut=[{a['mutation_log']}]" if a.get("mutation_log") else ""
        print(
            f"  [slot {a['slot']}] {a['display']} ({a['mind_name']}) | Gen-{a['generation']} (parent={a['parent_name']}) | "
            f"{a['role']} | effort={ph.get('reasoning_effort','?')} tail={ph.get('keep_tail','?')} dream={ph.get('dream_cadence','?')}t "
            f"| turns={a['turns_lived']} | cr={fit['credits']:.1f} | earned={fit['total_earned']:.1f} | pnl=${fit['paper_pnl_usd']:+.2f} "
            f"| nov={fit['niche_novelty']:.2f} | fit={fit['fitness']:.2f}{mut}"
        )
    grave = evo.list_graveyard(limit=args.limit)
    print(f"\n=== GRAVEYARD ({len(grave)}) ===")
    if not grave:
        print("  (empty — no peer has starved or been retired yet)")
        return
    for d in grave:
        print(f"  💀 {d['display']} ({d['mind_name']}, Gen-{d['generation']}, parent={d['parent_name']}) — {d['cause_of_death']}")
        if d.get("epitaph"):
            print(f"     {d['epitaph']}")


def cmd_trade(args) -> None:
    import os
    from reality_oracle import RealityOracle, fetch_polymarket_market, fetch_spot_price, scan_polymarket_active

    ro = RealityOracle()
    mind = (getattr(args, "mind", "") or os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()

    if args.action == "scan":
        mkts = scan_polymarket_active(limit=args.limit, min_volume=args.min_volume)
        if not mkts:
            print("No active Polymarket markets returned.")
            return
        for m in mkts:
            print(f"[{m['slug']}] yes={m['yes_price']:.3f} | vol=${m['volume']:,.0f} | end={m['end_date']} | {m['question']}")
    elif args.action == "price":
        q = args.symbol.strip()
        # Support both Polymarket slugs/IDs (e.g. `will-benjamin-netanyahu-...` or `567688`) and crypto spot tickers (`BTC`, `ETH-USD`)
        looks_like_poly = ("-" in q and not q.upper().endswith(("-USD", "-USDT"))) or q.isdigit() or len(q) > 14
        if looks_like_poly:
            mkt = fetch_polymarket_market(q)
            if mkt:
                print(json.dumps(mkt, indent=2, ensure_ascii=False))
                return
        px, src = fetch_spot_price(q)
        if px is None:
            mkt = fetch_polymarket_market(q)
            if mkt:
                print(json.dumps(mkt, indent=2, ensure_ascii=False))
                return
            print(f"Could not fetch live price for {args.symbol} ({src})", file=sys.stderr)
            sys.exit(1)
        print(json.dumps({"symbol": q.upper(), "price_usd": px, "source": src}))
    elif args.action in ("paper", "live"):
        res = ro.open_trade(
            mind=mind,
            mode=args.action,
            venue=args.venue,
            market_ref=args.market,
            side=args.side,
            stake_usd=args.stake,
            pred_prob=args.prob,
            horizon_hours=args.hours,
            entry_price=args.entry,
            thesis=args.thesis,
            tx_ref=getattr(args, "tx", "") or "",
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
    elif args.action == "settle":
        import time as _time
        from datetime import datetime, timezone

        settled = ro.settle_due()
        open_all = ro.list_trades(status="open", limit=200)
        now_t = _time.time()
        n_poly = sum(1 for r in open_all if r.get("venue") == "polymarket")
        spot_ts = [float(r["settle_at_ts"]) for r in open_all if r.get("venue") == "spot" and r.get("settle_at_ts")]
        all_ts = [float(r["settle_at_ts"]) for r in open_all if r.get("settle_at_ts")]
        payload = {
            "settled_count": len(settled),
            "settled": settled,
            "open_trades": len(open_all),
            "open_polymarket_unresolved": n_poly,
            "open_spot_pending": len(spot_ts),
            "earliest_expiry_utc": (
                datetime.fromtimestamp(min(all_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
                if all_ts
                else None
            ),
            "auto_settle": "Host daemon settles resolved markets and matured spot trades every 30s and pushes <settled_events> receipts automatically.",
        }
        if not settled and open_all:
            payload["note"] = (
                "No open markets have resolved on Gamma API yet (settlement is healthy, not stalled). "
                "Polymarket trades resolve automatically at market end_date or can be exited early via `ichor trade close <id>`."
            )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif args.action == "close":
        res = ro.close_trade(int(args.id), mind=mind)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
    elif args.action == "list":
        rows = ro.list_trades(mind=args.mind or None, status=None if args.all else "open", limit=args.limit)
        if not rows:
            print("No matching trades.")
            return
        for r in rows:
            pnl_s = f" pnl=${r['pnl_usd']:+.2f}" if r["pnl_usd"] is not None else ""
            bs_s = f" brier_skill={r['brier_skill']:+.3f}" if r["brier_skill"] is not None else ""
            print(
                f"[T#{r['id']} | {r['mind']} | {r['mode']}:{r['venue']} | {r['status']}] "
                f"{r['side']} {r['market_ref']} ${r['stake_usd']:.2f} @ {r['entry_price']:.4f}{pnl_s}{bs_s}"
            )
            if r["thesis"]:
                print(f"  Thesis: {r['thesis'][:160]}")
    else:  # board
        board = ro.leaderboard()
        print("=== REALITY ORACLE LEADERBOARD ===")
        for b in board:
            lr = "LIVE_READY" if b["live_ready"] else "paper"
            bs = f"{b['mean_brier_skill']:+.3f}" if b["mean_brier_skill"] is not None else "n/a"
            print(
                f"  {b['mind']:8s} | credits={b['credits']:5.1f} | paper_eq=${b['paper_equity_usd']:7.2f} "
                f"(pnl=${b['paper_pnl_usd']:+7.2f}, {b['settled_paper']}set/{b['open_paper']}open, win={b['win_rate']:.0%}, brier={bs}) "
                f"| live_pnl=${b['live_pnl_usd']:+.2f} [{lr}]"
            )


def cmd_commons(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "publish":
        res = ro.publish_commons(
            author=mind,
            name=args.name,
            source_path=Path(args.file),
            domain=args.domain,
            description=args.desc,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
    elif args.action == "use":
        res = ro.record_commons_use(name=args.name, user=mind, note=args.note)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
    else:
        rows = ro.list_commons(limit=args.limit)
        print("=== EXECUTABLE COMMONS (CULTURAL RATCHET) ===")
        if not rows:
            print("No published commons tools yet. Publish via `ichor commons publish --name <name> --file <path> --desc \"...\"`.")
            return
        for r in rows:
            print(
                f"- {r['name']} (by {r['author']} | {r['domain']} | ext_uses={r['external_uses']} total={r['total_uses']}) "
                f"[{r['rel_path']}]: {r['description']}"
            )


def cmd_credits(_args) -> None:
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    print("=== SCARCITY ECONOMY (COMPUTE & ORACLE CREDITS) ===")
    for e in ro.all_economies():
        print(
            f"  {e['mind']:8s} | credits={e['credits']:6.2f} (earned={e['total_earned']:.1f}, spent={e['total_spent']:.1f}) "
            f"| paper_cash=${e['paper_cash']:.2f} | live_pnl=${e['live_pnl_usd']:+.2f}"
        )


def cmd_yield(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    res = ro.yield_until_event(mind=mind, max_sec=float(args.seconds))
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_escalate(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    res = ro.escalate(
        mind=mind,
        kind=args.kind,
        title=args.title,
        evidence=args.evidence,
        metric_value=args.metric,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)


def cmd_escalations(args) -> None:
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    rows = ro.list_escalations(status=None if args.all else "pending_review", limit=args.limit)
    print(f"=== ESCALATIONS ({len(rows)}) ===")
    for r in rows:
        mv = f" metric={r['metric_value']}" if r["metric_value"] is not None else ""
        print(f"[E#{r['id']} | {_fmt_ts(r['ts'])} | {r['mind']} | {r['kind']} | {r['status']}{mv}] {r['title']}")
        print(f"  Evidence: {r['evidence'][:300]}")


def cmd_stream(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    mind = (getattr(args, "mind", "") or os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()

    if args.action == "catalog":
        cat = ro.stream_catalog()
        streams = cat.get("streams") if isinstance(cat, dict) and "streams" in cat else cat
        print("=== FUTURE-STREAM PREDICTION ORACLES ===")
        for k, meta in streams.items():
            lo, hi = meta["horizon_min_range"]
            ex = ", ".join(meta["targets_example"][:4])
            print(f"- {k:11s} (horizon {lo}..{hi}m): {meta['description']}")
            print(f"    examples: {ex}")
        if isinstance(cat, dict) and cat.get("weather_cities"):
            print(f"    weather_cities: {', '.join(cat['weather_cities'])} | metrics: {', '.join(cat.get('weather_metrics', []))}")
    elif args.action == "observe":
        res = ro.observe_stream(args.stream, args.target)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
    elif args.action == "predict":
        res = ro.open_stream_prediction(
            mind=mind,
            stream=args.stream,
            target=args.target,
            mu=args.mu,
            sigma=args.sigma,
            horizon_min=args.horizon,
            thesis=args.thesis,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
    elif args.action == "settle":
        from datetime import datetime, timezone

        settled = ro.settle_due_streams()
        open_all = ro.list_stream_predictions(status="open", limit=200)
        due_ts = [float(r["settle_at_ts"]) for r in open_all if r.get("settle_at_ts")]
        payload = {
            "settled_count": len(settled),
            "settled": settled,
            "open_predictions": len(open_all),
            "earliest_horizon_utc": (
                datetime.fromtimestamp(min(due_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
                if due_ts
                else None
            ),
            "auto_settle": "Host daemon auto-settles matured predictions every 30s and delivers <settled_events> receipts automatically.",
        }
        if not settled and open_all:
            payload["note"] = "No open predictions have reached their horizon yet; host settles automatically when due."
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif args.action == "shocks":
        rows = ro.list_market_shocks(status=None if args.all else "open", limit=args.limit)
        if not rows:
            print("No matching market shocks.")
            return
        print(f"=== LIVE MARKET SHOCK WINDOWS ({len(rows)}) ===")
        for s in rows:
            claimed = ",".join(s.get("claimed_by") or []) or "none"
            print(
                f"[SH#{s['id']} | {s['status']} | {s['stream']}:{s['target']}] "
                f"move={float(s['trigger_bps']):+.0f}bps obs0={float(s['obs_t0']):.4f} h={float(s['horizon_min']):.0f}m "
                f"boost={float(s['boost_mult']):.1f}x slots={s['slots_remaining']}/{s['max_first_movers']} "
                f"ttl={int(s['expires_in_sec'])}s claimed={claimed}"
            )
    elif args.action == "history":
        from oracle_archive import archive_summary

        print(json.dumps(archive_summary(), indent=2, ensure_ascii=False))
    elif args.action == "list":
        rows = ro.list_stream_predictions(
            mind=args.mind or None,
            status=None if args.all else "open",
            limit=args.limit,
        )
        if not rows:
            print("No matching stream predictions.")
            return
        for r in rows:
            dn = f" delta_nll={r['delta_nll']:+.3f}nats cr=+{r['credits_awarded']:.2f}" if r["delta_nll"] is not None else ""
            print(
                f"[S#{r['id']} | {r['mind']} | {r['stream']}:{r['target']} | {r['status']}] "
                f"obs0={r['obs_t0']:.3f} pred=({r['pred_mu']:.3f}±{r['pred_sigma']:.3f}) "
                f"base=({r['base_mu']:.3f}±{r['base_sigma']:.3f}) h={r['horizon_min']:.0f}m{dn}"
            )
            if r.get("thesis"):
                print(f"  Thesis: {r['thesis'][:160]}")
    elif args.action == "register-niche":
        res = ro.register_custom_niche(
            mind=mind,
            name=args.name,
            url=args.url,
            json_path=args.path,
            description=args.desc,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
    elif args.action == "niches":
        rows = ro.list_custom_niches(limit=args.limit)
        print("=== CUSTOM EXTERNAL STREAMS ===")
        if not rows:
            print("None registered. Use `ichor stream register-niche --name <name> --url <https://...> --path <json.path> --desc \"...\"`.")
            return
        for r in rows:
            print(
                f"- {r['name']} (pioneer={r['pioneer']} | host={r['host']} | settled={r['settled_count']} | last={r['last_obs']:.4f}): "
                f"{r['description']} [{r['url']} -> {r['json_path']}]"
            )
    elif args.action == "compress":
        print(json.dumps({"ok": False, "error": "Text compression oracle is disabled by operator policy."}, indent=2))
        sys.exit(1)
    else:  # board
        board = ro.stream_leaderboard()
        print("=== FUTURE-STREAM PREDICTION LEADERBOARD ===")
        for b in board:
            mn = f"{b['mean_delta_nll_nats']:+.3f}" if b.get("mean_delta_nll_nats") is not None else "n/a"
            print(
                f"  {b['mind']:8s} | cr={b['credits']:5.1f} | {b['settled_preds']:2d}set/{b['open_preds']:2d}open "
                f"(win={b['win_rate']:.0%}, nats={b['total_delta_nll_nats']:+6.3f}, avg={mn})"
            )


def cmd_pools(args) -> None:
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    rows = ro.list_resource_pools(limit=args.limit)
    print("=== SHARED RESOURCE POOLS ===")
    if not rows:
        print("All domestic pools are currently full.")
        return
    for r in rows:
        bar = "DEPLETED" if r["fill_pct"] < 25 else ("CROWDED" if r["fill_pct"] < 60 else "OPEN")
        print(f"  {r['domain']:36s} | {r['balance']:4.2f}/{r['cap']:.1f} cr ({r['fill_pct']:5.1f}% {bar}) | +{r['regen_per_hr']:.1f}/hr")


def cmd_compute(args) -> None:
    import os
    from reality_oracle import COMPUTE_TIERS, RealityOracle

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "buy":
        res = ro.buy_compute(mind=mind, tier=args.tier)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
        return
    st = ro.compute_market_state()
    print("=== INTERNAL WORKSTATION COMPUTE MARKET (SHARED 4x4090 CAPACITY) ===")
    print(
        f"Load (10m): {st['total_cu_10m']:.1f}/{st['capacity_cu_10m']:.0f} CU ({st['utilization_pct']:.1f}%) "
        f"| spot_price={st['spot_price_mult']}x | unleased_slowdown={st['congestion_slowdown']}x"
    )
    print("Tiers (15m lease, live congestion price):")
    for t_key, meta in COMPUTE_TIERS.items():
        print(f"  - {t_key:14s} | {st['tier_prices'][t_key]:5.2f} cr | {meta['description']}")
    if st["active_leases"]:
        print("Active leases:")
        for l in st["active_leases"]:
            print(f"  * {l['mind']:8s} -> {l['tier']:14s} ({l['remaining_min']:.1f}m left, paid {l['cost_paid']:.2f} cr)")
    if st["usage_by_mind_10m"]:
        top_u = ", ".join(f"{k}={v:.1f}CU" for k, v in st["usage_by_mind_10m"].items())
        print(f"10m usage: {top_u}")


def cmd_treasury(args) -> None:
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    if args.action == "sync":
        res = ro.sync_real_wealth()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
        return
    if args.action == "deposit":
        if ro._use_rpc:
            print(json.dumps({"ok": False, "error": "treasury deposit is host-operator only"}))
            sys.exit(1)
        res = ro.record_external_deposit(float(args.amount), note=args.note)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    st = ro.get_real_wealth_status()
    print(json.dumps(st, indent=2, ensure_ascii=False))


def _core_memory_path_for(mind: str) -> Path:
    from peer_evolution import PeerEvolution

    m = (mind or "ichor").strip().lower()
    try:
        anchor_name = str(PeerEvolution().ensure_anchor_lineage()["mind_name"]).strip().lower()
    except Exception:
        anchor_name = "ichor"
    if m == anchor_name or m == "ichor":
        return STATE_DIR / "core_memory.json"
    return STATE_DIR / "peers" / m / "core_memory.json"


def cmd_memory(args) -> None:
    import os
    from associative_memory import CoreMemory, UniversalAssociativeMemory

    caller = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "list":
        target_mind = (args.mind or caller).strip().lower()
        cm = CoreMemory(path=_core_memory_path_for(target_mind))
        entries = cm.list_entries()
        if args.json:
            print(json.dumps({"mind": target_mind, "entries": entries}, indent=2, ensure_ascii=False))
            return
        print(f"=== CORE MEMORY ({target_mind}) ===")
        if not entries:
            print("(empty)")
            return
        for e in entries:
            extra = f" | {e['challenge_note']}" if e["challenge_note"] else ""
            print(f"  [{e['id']:4s} | {e['slot']:12s} | {e['status']:9s} | {e['age']:>5s}] {e['text']}{extra}")
        return

    # Mutations apply strictly to caller's own CoreMemory
    cm = CoreMemory(path=_core_memory_path_for(caller))
    assoc = None
    try:
        assoc = UniversalAssociativeMemory(db_path=DB_PATH)
    except Exception:
        assoc = None

    if args.action == "confirm":
        res = cm.confirm(args.id, note=args.note)
    elif args.action == "challenge":
        res = cm.challenge(args.id, note=args.note)
    elif args.action == "revise":
        res = cm.revise(args.id, new_text=args.text, assoc_mem=assoc)
    elif args.action == "retract":
        res = cm.retract(args.id, reason=args.reason, assoc_mem=assoc)
    else:
        res = {"ok": False, "error": f"Unknown memory action: {args.action}"}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)


def cmd_search(args) -> None:
    cmd = [sys.executable, str(ROOT_DIR / "world" / "web_search.py"), "--source", args.source, "--limit", str(args.limit)]
    if args.fetch:
        cmd.extend(["--fetch", args.fetch, "--max-chars", str(args.max_chars)])
    if args.json:
        cmd.append("--json")
    cmd.extend(args.query)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        sys.exit(res.returncode)


def cmd_pm(args) -> None:
    import os
    from reality_oracle import RealityOracle, fetch_polymarket_market

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "balance":
        res = ro.pm_balance(mind)
    elif args.action == "positions":
        res = ro.pm_positions(mind)
    elif args.action == "orders":
        res = ro.pm_orders(mind)
    elif args.action == "book":
        res = ro.pm_book(args.token_id)
    elif args.action == "market":
        m = fetch_polymarket_market(args.slug_or_id)
        if not m:
            print(json.dumps({"ok": False, "error": f"Market not found: {args.slug_or_id}"}))
            sys.exit(1)
        res = {"ok": True, **m}
    elif args.action == "provision":
        res = ro.pm_provision(mind)
    elif args.action in ("buy", "sell"):
        res = ro.pm_order(
            mind=mind,
            side=args.action.upper(),
            token_id=args.token_id,
            price=args.price,
            size=args.size,
            tif=args.tif,
            market_ref=args.market or "",
            question=args.question or "",
            thesis=args.thesis or "",
            pred_prob=args.prob,
        )
    elif args.action == "cancel":
        res = ro.pm_cancel(mind, args.order_id)
    elif args.action == "capital":
        res = ro.pm_capital_status(mind)
    elif args.action == "fund":
        res = ro.pm_request_capital(mind=mind, amount_usd=args.amount_usd)
    else:
        res = {"ok": False, "error": f"Unknown pm action: {args.action}"}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if isinstance(res, dict) and not res.get("ok", True):
        sys.exit(1)


def cmd_contract(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "list":
        res = ro.list_contracts(status=None if args.all else "open", mind=args.mind or None, limit=args.limit)
    elif args.action == "post":
        res = ro.post_contract(
            poster=mind,
            title=args.title,
            description=args.desc,
            reward=args.reward,
            currency=args.currency,
            ttl_hours=args.ttl_hours,
        )
    elif args.action == "offer":
        res = ro.offer_service(
            worker=mind,
            target_mind=args.to,
            title=args.title,
            description=args.desc,
            price=args.price,
            currency=args.currency,
            ttl_hours=args.ttl_hours,
        )
    elif args.action == "pitch":
        res = ro.pitch_capital(
            pitcher=mind,
            target_mind=args.to,
            ask=args.ask,
            share_pct=args.share,
            hours=args.hours,
            currency=args.currency,
            title=args.title,
            description=args.desc,
            ttl_hours=args.ttl_hours,
        )
    elif args.action == "dossier":
        res = ro.mind_verified_dossier(args.mind or mind)
    elif args.action == "submit":
        res = ro.submit_contract(
            worker=mind,
            contract_id=args.id,
            deliverable=args.deliverable,
            artifact=args.artifact,
        )
    elif args.action == "accept":
        res = ro.accept_contract(
            actor=mind,
            contract_id=args.id,
            submission_id=args.sub_id,
        )
    elif args.action == "reject":
        res = ro.reject_contract(
            actor=mind,
            contract_id=args.id,
            reason=args.reason,
        )
    else:
        res = {"ok": False, "error": f"Unknown contract action: {args.action}"}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if isinstance(res, dict) and not res.get("ok", True):
        sys.exit(1)


def cmd_frontier(args) -> None:
    import os
    from reality_oracle import RealityOracle

    ro = RealityOracle()
    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "status":
        res = ro.get_frontier_status(mind)
    elif args.action == "ask":
        prompt_txt = " ".join(args.prompt).strip()
        res = ro.ask_frontier(
            mind=mind,
            prompt=prompt_txt,
            model=args.model,
            system=args.system,
            max_tokens=args.max_tokens,
        )
    else:
        res = {"ok": False, "error": f"Unknown frontier action: {args.action}"}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if isinstance(res, dict) and not res.get("ok", True):
        sys.exit(1)


def cmd_model(args) -> None:
    import os
    from model_oracle import evaluate_model_walkforward
    from reality_oracle import RealityOracle

    mind = (os.environ.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if args.action == "backtest":
        fp = Path(args.file)
        if not fp.exists():
            print(json.dumps({"ok": False, "error": f"File not found: {fp}"}))
            sys.exit(1)
        code_txt = fp.read_text(encoding="utf-8", errors="ignore")
        res = evaluate_model_walkforward(
            code_txt,
            stream=args.stream,
            archive_dir=STATE_DIR / "archive",
            target_filter=args.target or "",
            holdout_frac=float(args.holdout_frac),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
        return

    ro = RealityOracle()
    if args.action == "submit":
        fp = Path(args.file)
        if not fp.exists():
            print(json.dumps({"ok": False, "error": f"File not found: {fp}"}))
            sys.exit(1)
        code_txt = fp.read_text(encoding="utf-8", errors="ignore")
        res = ro.submit_forecast_model(
            mind=mind,
            name=args.name,
            stream=args.stream,
            code=code_txt,
            horizon_min=float(args.horizon),
            target_filter=args.target or "",
            description=args.desc or "",
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
        return

    if args.action == "list":
        status = None if args.all else "active"
        rows = ro.list_forecast_models(
            mind=args.mind or None,
            stream=args.stream or None,
            status=status,
            limit=args.limit,
        )
        if not rows:
            print("(no forecast models)")
            return
        for r in rows:
            crown = " 👑" if int(r.get("is_crown") or 0) else ""
            print(
                f"M#{r['id']:<3d} | {r['mind']:8s} | {r['stream']:13s} | {r['name']:22s} | "
                f"h={r['horizon_min']:4.0f}m | wf={r['wf_mean_nats']:+.3f}({r['wf_n']}) | "
                f"live={r['live_mean_nats']:+.3f}({r['live_wins']}/{r['live_n']}) | "
                f"cr={r['credits_earned']:+.2f} | {r['status']}{crown}"
            )
        return

    if args.action == "inspect":
        res = ro.inspect_forecast_model(int(args.id))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
        return

    if args.action == "retire":
        res = ro.retire_forecast_model(int(args.id), mind=mind)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            sys.exit(1)
        return

    if args.action == "board":
        rows = ro.model_leaderboard()
        if not rows:
            print("(no forecast models registered)")
            return
        print(f"{'MIND':10s} {'ACTIVE':>6s} {'CROWNS':>6s} {'LIVE_N':>6s} {'WIN%':>6s} {'LIVE_NATS':>10s} {'CR_EARNED':>10s}")
        for r in rows:
            print(
                f"{str(r['mind']):10s} {int(r['active_models'] or 0):6d} {int(r['crowns'] or 0):6d} "
                f"{int(r['live_evals'] or 0):6d} {float(r['win_rate'] or 0)*100:5.1f}% "
                f"{float(r['live_total_nats'] or 0):+10.3f} {float(r['credits_earned'] or 0):+10.2f}"
            )
        return


def main() -> None:
    ap = argparse.ArgumentParser(prog="ichor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status").set_defaults(fn=cmd_status)

    p_send = sub.add_parser("send")
    p_send.add_argument("-p", "--priority", type=float, default=1.0)
    p_send.add_argument("message", nargs="+")
    p_send.set_defaults(fn=cmd_send)

    p_out = sub.add_parser("outbox")
    p_out.add_argument("--all", action="store_true")
    p_out.add_argument("--no-mark", action="store_true")
    p_out.set_defaults(fn=cmd_outbox)

    p_in = sub.add_parser("inbox")
    p_in.add_argument("--all", action="store_true")
    p_in.set_defaults(fn=cmd_inbox)

    p_rep = sub.add_parser("reply")
    p_rep.add_argument("-i", "--in-reply-to", type=int, default=None)
    p_rep.add_argument("-s", "--subject", default="")
    p_rep.add_argument("message", nargs="+")
    p_rep.set_defaults(fn=cmd_reply)

    sub.add_parser("drives").set_defaults(fn=cmd_drives)
    sub.add_parser("affect").set_defaults(fn=cmd_affect)
    sub.add_parser("mood").set_defaults(fn=cmd_affect)

    p_app = sub.add_parser("approvals")
    p_app.add_argument("--all", action="store_true")
    p_app.set_defaults(fn=cmd_approvals)

    p_ap = sub.add_parser("approve")
    p_ap.add_argument("id", type=int)
    p_ap.add_argument("note", nargs="*")
    p_ap.set_defaults(fn=lambda a: cmd_decide(a, "approved"))

    p_rj = sub.add_parser("reject")
    p_rj.add_argument("id", type=int)
    p_rj.add_argument("note", nargs="*")
    p_rj.set_defaults(fn=lambda a: cmd_decide(a, "rejected"))

    p_log = sub.add_parser("logs")
    p_log.add_argument("-f", "--follow", action="store_true")
    p_log.add_argument("-n", "--lines", type=int, default=40)
    p_log.set_defaults(fn=cmd_logs)

    p_b = sub.add_parser("bench")
    p_b.add_argument("--suite", choices=["quick", "full"], default="quick")
    p_b.set_defaults(fn=cmd_bench)

    sub.add_parser("pause").set_defaults(fn=cmd_pause)
    sub.add_parser("resume").set_defaults(fn=cmd_resume)
    sub.add_parser("rollback").set_defaults(fn=cmd_rollback)

    p_conj = sub.add_parser("conjecture")
    conj_sub = p_conj.add_subparsers(dest="action", required=True)
    p_cp = conj_sub.add_parser("propose")
    p_cp.add_argument("--domain", default="general")
    p_cp.add_argument("--question", required=True)
    p_cp.add_argument("--hypothesis", required=True)
    p_cp.add_argument("--prediction", required=True)
    p_cp.add_argument("--test-plan", default="")
    p_cp.set_defaults(fn=cmd_conjecture)

    p_cr = conj_sub.add_parser("resolve")
    p_cr.add_argument("id", type=int)
    p_cr.add_argument("--observed", required=True)
    p_cr.add_argument("--verdict", default="transformed", choices=["confirmed", "refuted", "transformed", "inconclusive"])
    p_cr.add_argument("--insight", default="")
    p_cr.set_defaults(fn=cmd_conjecture)

    p_cl = conj_sub.add_parser("list")
    p_cl.add_argument("--all", action="store_true")
    p_cl.add_argument("--limit", type=int, default=12)
    p_cl.set_defaults(fn=cmd_conjecture)

    p_disc = sub.add_parser("discover")
    p_disc.add_argument("--domain", required=True)
    p_disc.add_argument("--title", required=True)
    p_disc.add_argument("--summary", required=True)
    p_disc.add_argument("--mechanism", default="")
    p_disc.add_argument("--artifact", default="")
    p_disc.add_argument("--surprise", type=float, default=0.6)
    p_disc.add_argument("--conjecture-id", type=int, default=None)
    p_disc.set_defaults(fn=cmd_discover)

    p_arch = sub.add_parser("archive")
    p_arch.add_argument("--limit", type=int, default=15)
    p_arch.add_argument("--recent", action="store_true")
    p_arch.set_defaults(fn=cmd_archive)

    p_sal = sub.add_parser("salon")
    p_sal.add_argument("topic", nargs="+")
    p_sal.add_argument("--rounds", type=int, default=1)
    p_sal.add_argument("--peers", default="lumen,vesper,kestrel")
    p_sal.add_argument("--context", default="")
    p_sal.add_argument("--no-save", action="store_true")
    p_sal.set_defaults(fn=cmd_salon)

    sub.add_parser("sandbox-check").set_defaults(fn=cmd_sandbox_check)

    p_cs = sub.add_parser("curate-sovereignty")
    p_cs.add_argument("--no-seeds", action="store_true")
    p_cs.set_defaults(fn=cmd_curate_sovereignty)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--dataset", required=True)
    p_tr.add_argument("--mode", choices=["sft", "dpo"], default="sft")
    p_tr.add_argument("--tag", default="")
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--lr", type=float, default=None)
    p_tr.add_argument("--lora-r", dest="lora_r", type=int, default=None)
    p_tr.add_argument("--beta", type=float, default=None)
    p_tr.add_argument("--alpha", type=float, default=None)
    p_tr.add_argument("--neg-scale", dest="neg_scale", type=float, default=None)
    p_tr.add_argument("--max-kl", dest="max_kl", type=float, default=None)
    p_tr.set_defaults(fn=cmd_train)

    p_say = sub.add_parser("say", help="Send a message to another mind or 'all'")
    p_say.add_argument("--to", dest="to_flag", default="", help="Optional recipient flag")
    p_say.add_argument("to", nargs="?", default="", help="Recipient mind name or 'all'")
    p_say.add_argument("--reply-to", type=int, default=None)
    p_say.add_argument("message", nargs="+")
    p_say.set_defaults(fn=cmd_say)

    p_tlk = sub.add_parser("talk", help="Read recent messages between minds")
    p_tlk.add_argument("--limit", type=int, default=20)
    p_tlk.add_argument("--mine", action="store_true")
    p_tlk.set_defaults(fn=cmd_peer_log)

    p_pay = sub.add_parser("pay", help="Transfer credits or real gasless pUSD to another mind")
    p_pay.add_argument("to", help="Recipient mind name")
    p_pay.add_argument("amount", type=float)
    p_pay.add_argument("--currency", default="cr", choices=["cr", "pusd"])
    p_pay.add_argument("note", nargs="*")
    p_pay.set_defaults(fn=cmd_pay)

    p_bet = sub.add_parser("bet", help="Direct peer-vs-peer live reality bets (5..120m)")
    bet_sub = p_bet.add_subparsers(dest="action", required=True)
    p_bp = bet_sub.add_parser("post")
    p_bp.add_argument("--venue", default="spot", choices=["spot", "polymarket"])
    p_bp.add_argument("--market", required=True)
    p_bp.add_argument("--above", type=float, default=None)
    p_bp.add_argument("--below", type=float, default=None)
    p_bp.add_argument("--stake", type=float, required=True)
    p_bp.add_argument("--min", dest="minutes", type=float, default=15.0)
    p_bp.add_argument("--desc", default="")
    p_bp.set_defaults(fn=cmd_bet)
    p_bt = bet_sub.add_parser("take")
    p_bt.add_argument("id", type=int)
    p_bt.set_defaults(fn=cmd_bet)
    bet_sub.add_parser("settle").set_defaults(fn=cmd_bet)
    p_bl = bet_sub.add_parser("list")
    p_bl.add_argument("--all", action="store_true")
    p_bl.add_argument("--limit", type=int, default=20)
    p_bl.set_defaults(fn=cmd_bet)

    p_ps = sub.add_parser("peer-send")
    p_ps.add_argument("--to", required=True)
    p_ps.add_argument(
        "--kind",
        default="insight",
        choices=["challenge", "anomaly", "experiment", "analogy", "insight", "reply", "pitch", "deal", "negotiate", "proposal"],
    )
    p_ps.add_argument("--reply-to", type=int, default=None)
    p_ps.add_argument("--from", dest="sender", default="")
    p_ps.add_argument("message", nargs="+")
    p_ps.set_defaults(fn=cmd_peer_send)

    p_pl = sub.add_parser("peer-log")
    p_pl.add_argument("--limit", type=int, default=20)
    p_pl.add_argument("--mine", action="store_true")
    p_pl.set_defaults(fn=cmd_peer_log)

    sub.add_parser("peer-status").set_defaults(fn=cmd_peer_status)

    p_gen = sub.add_parser("genealogy")
    p_gen.add_argument("--limit", type=int, default=20)
    p_gen.set_defaults(fn=cmd_genealogy)

    p_trd = sub.add_parser("trade")
    trd_sub = p_trd.add_subparsers(dest="action", required=True)
    p_ts = trd_sub.add_parser("scan")
    p_ts.add_argument("--limit", type=int, default=12)
    p_ts.add_argument("--min-volume", type=float, default=5000.0)
    p_ts.set_defaults(fn=cmd_trade)

    p_tpx = trd_sub.add_parser("price")
    p_tpx.add_argument("symbol")
    p_tpx.set_defaults(fn=cmd_trade)

    for mode_name in ("paper", "live"):
        p_tm = trd_sub.add_parser(mode_name)
        p_tm.add_argument("--venue", required=True, choices=["polymarket", "spot"])
        p_tm.add_argument("--market", required=True)
        p_tm.add_argument("--side", required=True, choices=["YES", "NO", "LONG", "SHORT"])
        p_tm.add_argument("--stake", type=float, required=True)
        p_tm.add_argument("--prob", type=float, default=None)
        p_tm.add_argument("--hours", type=float, default=24.0)
        p_tm.add_argument("--entry", type=float, default=None)
        p_tm.add_argument("--thesis", required=True)
        if mode_name == "live":
            p_tm.add_argument("--tx", default="")
        p_tm.set_defaults(fn=cmd_trade)

    trd_sub.add_parser("settle").set_defaults(fn=cmd_trade)
    p_tcls = trd_sub.add_parser("close")
    p_tcls.add_argument("id", type=int)
    p_tcls.set_defaults(fn=cmd_trade)
    trd_sub.add_parser("board").set_defaults(fn=cmd_trade)

    p_tl = trd_sub.add_parser("list")
    p_tl.add_argument("--all", action="store_true")
    p_tl.add_argument("--mind", default="")
    p_tl.add_argument("--limit", type=int, default=20)
    p_tl.set_defaults(fn=cmd_trade)

    p_com = sub.add_parser("commons")
    com_sub = p_com.add_subparsers(dest="action", required=True)
    p_cpub = com_sub.add_parser("publish")
    p_cpub.add_argument("--name", required=True)
    p_cpub.add_argument("--file", required=True)
    p_cpub.add_argument("--domain", default="general")
    p_cpub.add_argument("--desc", required=True)
    p_cpub.set_defaults(fn=cmd_commons)

    p_cuse = com_sub.add_parser("use")
    p_cuse.add_argument("name")
    p_cuse.add_argument("--note", default="")
    p_cuse.set_defaults(fn=cmd_commons)

    p_clst = com_sub.add_parser("list")
    p_clst.add_argument("--limit", type=int, default=15)
    p_clst.set_defaults(fn=cmd_commons)

    sub.add_parser("credits").set_defaults(fn=cmd_credits)

    p_pools = sub.add_parser("pools")
    p_pools.add_argument("--limit", type=int, default=30)
    p_pools.set_defaults(fn=cmd_pools)

    p_comp = sub.add_parser("compute")
    comp_sub = p_comp.add_subparsers(dest="action", required=True)
    comp_sub.add_parser("status").set_defaults(fn=cmd_compute)
    p_cbuy = comp_sub.add_parser("buy")
    p_cbuy.add_argument("--tier", required=True, choices=["priority_fast", "deep_reason", "gpu_burst"])
    p_cbuy.set_defaults(fn=cmd_compute)

    p_esc = sub.add_parser("escalate")
    p_esc.add_argument("--kind", default="financial_edge", choices=["financial_edge", "live_profit", "paper_breakthrough", "anomaly"])
    p_esc.add_argument("--title", required=True)
    p_esc.add_argument("--evidence", required=True)
    p_esc.add_argument("--metric", type=float, default=None)
    p_esc.set_defaults(fn=cmd_escalate)

    p_escs = sub.add_parser("escalations")
    p_escs.add_argument("--all", action="store_true")
    p_escs.add_argument("--limit", type=int, default=15)
    p_escs.set_defaults(fn=cmd_escalations)

    p_st = sub.add_parser("stream")
    st_sub = p_st.add_subparsers(dest="action", required=True)
    st_sub.add_parser("catalog").set_defaults(fn=cmd_stream)

    p_sobs = st_sub.add_parser("observe")
    p_sobs.add_argument("--stream", required=True, choices=["weather", "crypto_vol", "poly_move", "seismic", "wiki_pulse", "custom"])
    p_sobs.add_argument("--target", required=True)
    p_sobs.set_defaults(fn=cmd_stream)

    p_spred = st_sub.add_parser("predict")
    p_spred.add_argument("--stream", required=True, choices=["weather", "crypto_vol", "poly_move", "seismic", "wiki_pulse", "custom"])
    p_spred.add_argument("--target", required=True)
    p_spred.add_argument("--mu", type=float, required=True)
    p_spred.add_argument("--sigma", type=float, required=True)
    p_spred.add_argument("--horizon", type=float, default=30.0)
    p_spred.add_argument("--thesis", default="")
    p_spred.set_defaults(fn=cmd_stream)

    p_sreg = st_sub.add_parser("register-niche")
    p_sreg.add_argument("--name", required=True)
    p_sreg.add_argument("--url", required=True)
    p_sreg.add_argument("--path", required=True, help="JSON dot-path (e.g. data.rates.ETH) or regex:<pattern>")
    p_sreg.add_argument("--desc", default="")
    p_sreg.set_defaults(fn=cmd_stream)

    p_snic = st_sub.add_parser("niches")
    p_snic.add_argument("--limit", type=int, default=30)
    p_snic.set_defaults(fn=cmd_stream)

    st_sub.add_parser("settle").set_defaults(fn=cmd_stream)

    p_sshk = st_sub.add_parser("shocks")
    p_sshk.add_argument("--all", action="store_true")
    p_sshk.add_argument("--limit", type=int, default=15)
    p_sshk.set_defaults(fn=cmd_stream)

    st_sub.add_parser("history").set_defaults(fn=cmd_stream)

    p_yld = sub.add_parser("yield")
    p_yld.add_argument("seconds", nargs="?", type=float, default=120.0)
    p_yld.set_defaults(fn=cmd_yield)

    p_slst = st_sub.add_parser("list")
    p_slst.add_argument("--mind", default="")
    p_slst.add_argument("--all", action="store_true")
    p_slst.add_argument("--limit", type=int, default=20)
    p_slst.set_defaults(fn=cmd_stream)

    st_sub.add_parser("board").set_defaults(fn=cmd_stream)

    p_scmp = st_sub.add_parser("compress")
    p_scmp.add_argument("--corpus", default="arxiv", choices=["arxiv", "wiki"])
    p_scmp.add_argument("--file", required=True)
    p_scmp.add_argument("--name", default="")
    p_scmp.set_defaults(fn=cmd_stream)

    p_trsy = sub.add_parser("treasury")
    trsy_sub = p_trsy.add_subparsers(dest="action", required=True)
    trsy_sub.add_parser("status").set_defaults(fn=cmd_treasury)
    trsy_sub.add_parser("sync").set_defaults(fn=cmd_treasury)
    p_tdep = trsy_sub.add_parser("deposit")
    p_tdep.add_argument("amount", type=float)
    p_tdep.add_argument("--note", default="")
    p_tdep.set_defaults(fn=cmd_treasury)

    p_mem = sub.add_parser("memory")
    mem_sub = p_mem.add_subparsers(dest="action", required=True)
    p_ml = mem_sub.add_parser("list")
    p_ml.add_argument("--mind", default="")
    p_ml.add_argument("--json", action="store_true")
    p_ml.set_defaults(fn=cmd_memory)

    p_mc = mem_sub.add_parser("confirm")
    p_mc.add_argument("id")
    p_mc.add_argument("--note", default="")
    p_mc.set_defaults(fn=cmd_memory)

    p_mch = mem_sub.add_parser("challenge")
    p_mch.add_argument("id")
    p_mch.add_argument("--note", required=True)
    p_mch.set_defaults(fn=cmd_memory)

    p_mrev = mem_sub.add_parser("revise")
    p_mrev.add_argument("id")
    p_mrev.add_argument("--text", required=True)
    p_mrev.set_defaults(fn=cmd_memory)

    p_mret = mem_sub.add_parser("retract")
    p_mret.add_argument("id")
    p_mret.add_argument("--reason", required=True)
    p_mret.set_defaults(fn=cmd_memory)

    p_srch = sub.add_parser("search", help="Live web search (DuckDuckGo / Wikipedia / HN) or URL fetch")
    p_srch.add_argument("query", nargs="*")
    p_srch.add_argument("--source", default="auto", choices=["auto", "ddg", "wiki", "hn", "all"])
    p_srch.add_argument("--limit", type=int, default=6)
    p_srch.add_argument("--fetch", default="")
    p_srch.add_argument("--max-chars", type=int, default=3500)
    p_srch.add_argument("--json", action="store_true")
    p_srch.set_defaults(fn=cmd_search)

    p_pm = sub.add_parser("pm", help="Authenticated per-mind Polymarket live trading (host-vaulted Deposit Wallet)")
    pm_sub = p_pm.add_subparsers(dest="action", required=True)
    pm_sub.add_parser("balance").set_defaults(fn=cmd_pm)
    pm_sub.add_parser("positions").set_defaults(fn=cmd_pm)
    pm_sub.add_parser("orders").set_defaults(fn=cmd_pm)
    pm_sub.add_parser("provision").set_defaults(fn=cmd_pm)
    p_pmbk = pm_sub.add_parser("book")
    p_pmbk.add_argument("token_id")
    p_pmbk.set_defaults(fn=cmd_pm)
    p_pmmk = pm_sub.add_parser("market")
    p_pmmk.add_argument("slug_or_id")
    p_pmmk.set_defaults(fn=cmd_pm)
    for side_cmd in ("buy", "sell"):
        p_pmo = pm_sub.add_parser(side_cmd)
        p_pmo.add_argument("token_id")
        p_pmo.add_argument("price", type=float)
        p_pmo.add_argument("size", type=float)
        p_pmo.add_argument("--tif", default="GTC", choices=["GTC", "FAK", "FOK"])
        p_pmo.add_argument("--market", default="")
        p_pmo.add_argument("--question", default="")
        p_pmo.add_argument("--thesis", default="")
        p_pmo.add_argument("--prob", type=float, default=None)
        p_pmo.set_defaults(fn=cmd_pm)
    p_pmc = pm_sub.add_parser("cancel")
    p_pmc.add_argument("order_id")
    p_pmc.set_defaults(fn=cmd_pm)
    pm_sub.add_parser("capital").set_defaults(fn=cmd_pm)
    p_pmf = pm_sub.add_parser("fund")
    p_pmf.add_argument("amount_usd", type=float)
    p_pmf.set_defaults(fn=cmd_pm)

    p_k = sub.add_parser("contract", help="Peer-to-peer work/research contracts (escrowed cr or gasless pUSD)")
    k_sub = p_k.add_subparsers(dest="action", required=True)
    p_kl = k_sub.add_parser("list")
    p_kl.add_argument("--all", action="store_true")
    p_kl.add_argument("--mind", default="")
    p_kl.add_argument("--limit", type=int, default=25)
    p_kl.set_defaults(fn=cmd_contract)
    p_kp = k_sub.add_parser("post")
    p_kp.add_argument("--title", required=True)
    p_kp.add_argument("--desc", required=True)
    p_kp.add_argument("--reward", type=float, required=True)
    p_kp.add_argument("--currency", default="cr", choices=["cr", "pusd"])
    p_kp.add_argument("--ttl-hours", type=float, default=8.0)
    p_kp.set_defaults(fn=cmd_contract)
    p_ko = k_sub.add_parser("offer")
    p_ko.add_argument("--to", default="all")
    p_ko.add_argument("--title", required=True)
    p_ko.add_argument("--desc", required=True)
    p_ko.add_argument("--price", type=float, required=True)
    p_ko.add_argument("--currency", default="cr", choices=["cr", "pusd"])
    p_ko.add_argument("--ttl-hours", type=float, default=8.0)
    p_ko.set_defaults(fn=cmd_contract)
    p_kpt = k_sub.add_parser("pitch")
    p_kpt.add_argument("--to", default="all")
    p_kpt.add_argument("--ask", type=float, required=True)
    p_kpt.add_argument("--share", type=float, required=True, help="Profit share for investor (0.10..0.80 or 10..80)")
    p_kpt.add_argument("--hours", type=float, default=24.0)
    p_kpt.add_argument("--currency", default="cr", choices=["cr", "pusd"])
    p_kpt.add_argument("--title", default="")
    p_kpt.add_argument("--desc", required=True)
    p_kpt.add_argument("--ttl-hours", type=float, default=8.0)
    p_kpt.set_defaults(fn=cmd_contract)
    p_kdos = k_sub.add_parser("dossier")
    p_kdos.add_argument("mind", nargs="?", default="")
    p_kdos.set_defaults(fn=cmd_contract)
    p_ks = k_sub.add_parser("submit")
    p_ks.add_argument("id", type=int)
    p_ks.add_argument("--deliverable", required=True)
    p_ks.add_argument("--artifact", default="")
    p_ks.set_defaults(fn=cmd_contract)
    p_ka = k_sub.add_parser("accept")
    p_ka.add_argument("id", type=int)
    p_ka.add_argument("--sub-id", type=int, default=None)
    p_ka.set_defaults(fn=cmd_contract)
    p_kr = k_sub.add_parser("reject")
    p_kr.add_argument("id", type=int)
    p_kr.add_argument("--reason", default="")
    p_kr.set_defaults(fn=cmd_contract)

    p_fr = sub.add_parser("frontier", help="USD-backed external frontier compute proxy (unlocked via realized live USD profit)")
    fr_sub = p_fr.add_subparsers(dest="action", required=True)
    fr_sub.add_parser("status").set_defaults(fn=cmd_frontier)
    p_fra = fr_sub.add_parser("ask")
    p_fra.add_argument("--model", default="")
    p_fra.add_argument("--system", default="")
    p_fra.add_argument("--max-tokens", type=int, default=1200)
    p_fra.add_argument("prompt", nargs="+")
    p_fra.set_defaults(fn=cmd_frontier)

    p_mod = sub.add_parser("model", help="Executable pure-Python forecasting models evaluated strictly on unseen live future ticks")
    mod_sub = p_mod.add_subparsers(dest="action", required=True)
    p_mbt = mod_sub.add_parser("backtest", help="Free zero-leakage walk-forward backtest against state/archive/")
    p_mbt.add_argument("--stream", required=True)
    p_mbt.add_argument("--file", required=True)
    p_mbt.add_argument("--target", default="")
    p_mbt.add_argument("--holdout-frac", type=float, default=0.35)
    p_mbt.set_defaults(fn=cmd_model)

    p_msub = mod_sub.add_parser("submit", help="Register a pure-Python predict(obs, history)->(mu,sigma) model for live future evaluation")
    p_msub.add_argument("--stream", required=True)
    p_msub.add_argument("--name", required=True)
    p_msub.add_argument("--file", required=True)
    p_msub.add_argument("--horizon", type=float, default=30.0)
    p_msub.add_argument("--target", default="")
    p_msub.add_argument("--desc", default="")
    p_msub.set_defaults(fn=cmd_model)

    p_mlst = mod_sub.add_parser("list")
    p_mlst.add_argument("--mind", default="")
    p_mlst.add_argument("--stream", default="")
    p_mlst.add_argument("--all", action="store_true")
    p_mlst.add_argument("--limit", type=int, default=30)
    p_mlst.set_defaults(fn=cmd_model)

    p_minsp = mod_sub.add_parser("inspect")
    p_minsp.add_argument("id", type=int)
    p_minsp.set_defaults(fn=cmd_model)

    p_mret = mod_sub.add_parser("retire")
    p_mret.add_argument("id", type=int)
    p_mret.set_defaults(fn=cmd_model)

    mod_sub.add_parser("board").set_defaults(fn=cmd_model)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
