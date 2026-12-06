"""Message repair and reasoning cleanup used in SWE conversations."""

from __future__ import annotations

import re

from typing import Dict, List

from agent.turn_context import drop_stale_api_content

def repair_message_sequence(agent, messages: List[Dict]) -> int:
    """Collapse malformed role-alternation left in the live history.

    Providers (OpenAI, OpenRouter, Anthropic) expect strict alternation:
    after the system message, user/tool alternates with assistant, with
    no two consecutive user messages and no tool-result that doesn't
    follow an assistant-with-tool_calls. Violations cause silent empty
    responses on most providers, which triggers the empty-retry loop.

    This runs right before the API call as a defensive belt — by the
    time it fires, the scaffolding strip should already have prevented
    most shapes, but external callers (gateway multi-queue replay,
    session resume, cron, explicit conversation_history passed in by
    host code) can feed in already-broken histories.

    Repairs applied:
      0. Consecutive ``assistant`` messages with no intervening
         ``tool``/``user`` turn — merged into a single assistant turn
         (union of ``tool_calls``, concatenated ``content``). Strict
         OpenAI-compatible providers (DeepSeek v4, Moonshot/Kimi) reject
         a history where an ``assistant`` message carrying ``tool_calls``
         is immediately followed by another ``assistant`` message instead
         of its ``tool`` results — HTTP 400 "An assistant message with
         'tool_calls' must be followed by tool messages…". The split
         shape is produced by recovery/continuation paths that append an
         interim assistant turn (thinking-prefill, codex
         incomplete-continuation) or by host-fed / legacy-persisted /
         resumed histories. Refs #29148, #49147.
      1. Stray ``tool`` messages whose ``tool_call_id`` doesn't match
         any preceding assistant tool_call — dropped.
      2. Consecutive ``user`` messages — merged with newline separator
         so no user input is lost.

    Deliberately does NOT rewind orphan ``assistant(tool_calls)+tool``
    pairs that precede a user message — that pattern IS valid when the
    previous turn completed normally and the user jumped in to redirect
    before the model got a continuation turn (the ongoing dialog
    pattern). The empty-response scaffolding stripper handles the
    genuinely-broken variant via its flag-gated rewind.

    Returns the number of repairs made (for logging/telemetry).
    """
    if not messages:
        return 0

    repairs = 0

    # Pass 0: merge consecutive assistant messages. Runs BEFORE Pass 1 so
    # the merged turn's union of tool_call ids is known when Pass 1
    # validates which tool-result messages are orphans. Two assistant
    # messages are only adjacent here when nothing (no tool result, no
    # user turn) separates them — an intervening ``tool`` message means
    # two distinct, valid tool-call rounds that must NOT be merged.
    #
    # Codex Responses interim turns are exempt: the codex_responses
    # api_mode legitimately keeps multiple consecutive incomplete
    # assistant turns in history, each carrying its own encrypted
    # continuation state (codex_reasoning_items / codex_message_items)
    # that must be replayed verbatim. Collapsing them corrupts the
    # Responses replay chain (the duplicate-detection logic at
    # conversation_loop.py already de-dups identical codex interims).
    def _is_codex_interim(m: Dict) -> bool:
        return bool(
            m.get("codex_reasoning_items")
            or m.get("codex_message_items")
            or m.get("finish_reason") == "incomplete"
        )

    def _is_verification_candidate(m: Dict) -> bool:
        return m.get("finish_reason") in {
            "verification_required",
            "verify_hook_continue",
        }

    collapsed: List[Dict] = []
    for msg in messages:
        if (
            collapsed
            and isinstance(msg, dict)
            and msg.get("role") == "assistant"
            and isinstance(collapsed[-1], dict)
            and collapsed[-1].get("role") == "assistant"
            and not _is_codex_interim(msg)
            and not _is_codex_interim(collapsed[-1])
        ):
            prev = collapsed[-1]
            # Verification candidate collapsing: when the earlier assistant
            # message is a provisional candidate (finish_reason =
            # verification_required / verify_hook_continue), the later
            # response supersedes it for model replay — replace rather than
            # union. Both remain durable in state.db; this only affects the
            # in-memory sequence sent to the model. (#65919 §7)
            if _is_verification_candidate(prev):
                collapsed[-1] = msg
                repairs += 1
                continue
            # Union tool_calls (preserve order, both may carry them).
            prev_calls = list(prev.get("tool_calls") or [])
            new_calls = list(msg.get("tool_calls") or [])
            if new_calls:
                prev["tool_calls"] = prev_calls + new_calls
            elif prev_calls:
                prev["tool_calls"] = prev_calls
            # Concatenate plain-text content; leave multimodal (list)
            # content on either side alone to avoid mangling attachment
            # blocks — fall back to keeping the existing content.
            prev_content = prev.get("content")
            new_content = msg.get("content")
            if isinstance(prev_content, str) and isinstance(new_content, str):
                joined = "\n".join(
                    p for p in (prev_content.strip(), new_content.strip()) if p
                )
                prev["content"] = joined
            elif not prev_content and new_content is not None:
                prev["content"] = new_content
            # Carry reasoning_content from the later turn only if the
            # earlier turn lacks it (strict thinking providers require a
            # reasoning_content on the merged tool-call turn; the first
            # non-empty one suffices).
            if not prev.get("reasoning_content") and msg.get("reasoning_content"):
                prev["reasoning_content"] = msg["reasoning_content"]
            repairs += 1
            continue
        collapsed.append(msg)

    # Pass 1: drop stray tool messages that don't follow a known
    # assistant tool_call_id. Uses a rolling set of known ids refreshed
    # on each assistant message.
    #
    # Both ``id`` AND ``call_id`` are registered for every assistant
    # tool_call. In the Codex Responses API format the two differ
    # (``id`` = ``fc_...`` response-item id, ``call_id`` = ``call_...``
    # the function-call id), and a tool result's ``tool_call_id`` may be
    # matched against *either* depending on which code path built it
    # (the OpenAI-compatible path stores ``tc.id``; codex paths store
    # ``call_id``). Registering only ``id`` — as this pass did before —
    # made a valid tool result look orphaned whenever the assistant
    # tool_call carried a distinct ``call_id`` (or only ``call_id``); the
    # pass then dropped it, leaving the assistant tool_call unanswered and
    # producing an HTTP 400 on strict providers (DeepSeek, Kimi). Matching
    # on the *superset* of both keys achieves the same tolerance as
    # ``_get_tool_call_id_static``'s ``call_id || id`` — a match set must
    # accept every legitimate reference, not just the canonical one (#58168).
    known_tool_ids: set = set()
    filtered: List[Dict] = []
    for msg in collapsed:
        if not isinstance(msg, dict):
            filtered.append(msg)
            continue
        role = msg.get("role")
        if role == "assistant":
            known_tool_ids = set()
            for tc in (msg.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                for key in ("id", "call_id"):
                    tc_id = tc.get(key)
                    if tc_id:
                        known_tool_ids.add(tc_id)
            filtered.append(msg)
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if tc_id and tc_id in known_tool_ids:
                filtered.append(msg)
                # Consume the id so a SECOND tool result carrying the same
                # tool_call_id (duplicate from a retry/crash/session-resume
                # glitch) falls into the drop branch below instead of being
                # replayed — strict providers (DeepSeek) reject a duplicate
                # tool_call_id with HTTP 400 (#58327). Credit: #55436.
                known_tool_ids.discard(tc_id)
            else:
                repairs += 1
        else:
            if role == "user":
                # A user turn closes the tool-result run; subsequent
                # tool messages without a fresh assistant tool_call
                # are orphans.
                known_tool_ids = set()
            filtered.append(msg)

    # Pass 2: merge consecutive user messages. Preserves all user input
    # so nothing the user typed is lost.
    merged: List[Dict] = []
    for msg in filtered:
        if (
            merged
            and isinstance(msg, dict)
            and msg.get("role") == "user"
            and isinstance(merged[-1], dict)
            and merged[-1].get("role") == "user"
        ):
            prev = merged[-1]
            prev_content = prev.get("content", "")
            new_content = msg.get("content", "")
            # Only merge plain-text content; leave multimodal (list)
            # content alone — collapsing image/audio blocks risks
            # mangling the attachment structure.
            if isinstance(prev_content, str) and isinstance(new_content, str):
                prev["content"] = (
                    (prev_content + "\n\n" + new_content)
                    if prev_content and new_content
                    else (prev_content or new_content)
                )
                # Merged content invalidates the api_content sidecar (exact
                # bytes previously sent for the pre-merge message) — drop it
                # so replay can't substitute stale bytes.
                drop_stale_api_content(prev)
                repairs += 1
                continue
        merged.append(msg)

    if repairs > 0:
        # Rewrite in place so downstream paths (persistence, return
        # value, session DB flush) see the repaired sequence.
        messages[:] = merged

    return repairs

def strip_think_blocks(agent, content: str) -> str:
    """Remove reasoning/thinking blocks from content, returning only visible text.

    Handles four cases:
      1. Closed tag pairs (`` <think>… ``) — the common path when
         the provider emits complete reasoning blocks.
      2. Unterminated open tag at a block boundary (start of text or
         after a newline) — e.g. MiniMax M2.7 / NIM endpoints where the
         closing tag is dropped.  Everything from the open tag to end
         of string is stripped.  The block-boundary check mirrors
         ``gateway/stream_consumer.py``'s filter so models that mention
         `` <think>`` in prose aren't over-stripped.
      3. Stray orphan open/close tags that slip through.
      4. Tag variants: `` <think>``, ``<thinking>``, ``<reasoning>``,
         ``<REASONING_SCRATCHPAD>``, ``<thought>`` (Gemma 4), all
         case-insensitive.

    Additionally strips standalone tool-call XML blocks that some open
    models (notably Gemma variants on OpenRouter) emit inside assistant
    content instead of via the structured ``tool_calls`` field:
      * ``<tool_call>…</tool_call>``
      * ``<tool_calls>…</tool_calls>``
      * ``<tool_result>…</tool_result>``
      * ``<function_call>…</function_call>``
      * ``<function_calls>…</function_calls>``
      * ``<function name="…">…</function>`` (Gemma style)
    Ported from openclaw/openclaw#67318. The ``<function>`` variant is
    boundary-gated (only strips when the tag sits at start-of-line or
    after punctuation and carries a ``name="..."`` attribute) so prose
    mentions like "Use <function> in JavaScript" are preserved.
    """
    if not content:
        return ""
    # Coerce non-string content to text before any regex runs.  Providers
    # that return assistant ``content`` as a list of blocks (Anthropic via
    # OpenRouter emits ``[{"type":"text",...}, {"type":"thinking",...}]``) or
    # as a dict flow into this shared helper from several callers — most
    # notably ``_interim_assistant_visible_text`` reading a *stored* history
    # message whose content was persisted as a list.  A raw list/dict reaching
    # ``re.sub`` below raises ``TypeError: expected string or bytes-like
    # object, got 'list'``, which the outer conversation loop swallows and
    # retries forever (observed as an infinite "preparing terminal…" loop on
    # Anthropic models via OpenRouter).  Flatten here so every caller is safe.
    if not isinstance(content, str):
        if isinstance(content, list):
            _parts: list[str] = []
            for _part in content:
                if isinstance(_part, str):
                    _parts.append(_part)
                elif isinstance(_part, dict):
                    _ptype = str(_part.get("type") or "").strip().lower()
                    # Drop reasoning/thinking blocks outright — this function's
                    # whole job is to strip them, and their text lives under
                    # different keys ("thinking", "reasoning") per provider.
                    if _ptype in {"thinking", "reasoning", "redacted_thinking"}:
                        continue
                    _text = _part.get("text")
                    if isinstance(_text, str) and _text:
                        _parts.append(_text)
            content = "".join(_parts)
        elif isinstance(content, dict):
            content = str(content.get("text") or content.get("content") or "")
        else:
            content = str(content)
        if not content:
            return ""
    # 1. Closed tag pairs — case-insensitive for all variants so
    #    mixed-case tags (<THINK>, <Thinking>) don't slip through to
    #    the unterminated-tag pass and take trailing content with them.
    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL | re.IGNORECASE)
    content = re.sub(r'<thinking>.*?</thinking>', '', content, flags=re.DOTALL | re.IGNORECASE)
    content = re.sub(r'<reasoning>.*?</reasoning>', '', content, flags=re.DOTALL | re.IGNORECASE)
    content = re.sub(r'<REASONING_SCRATCHPAD>.*?</REASONING_SCRATCHPAD>', '', content, flags=re.DOTALL | re.IGNORECASE)
    content = re.sub(r'<thought>.*?</thought>', '', content, flags=re.DOTALL | re.IGNORECASE)
    # 1b. Tool-call XML blocks (openclaw/openclaw#67318). Handle the
    #     generic tag names first — they have no attribute gating since
    #     a literal <tool_call> in prose is already vanishingly rare.
    for _tc_name in ("tool_call", "tool_calls", "tool_result",
                      "function_call", "function_calls"):
        content = re.sub(
            rf'<{_tc_name}\b[^>]*>.*?</{_tc_name}>',
            '',
            content,
            flags=re.DOTALL | re.IGNORECASE,
        )
    # 1c. <function name="...">...</function> — Gemma-style standalone
    #     tool call. Only strip when the tag sits at a block boundary
    #     (start of text, after a newline, or after sentence-ending
    #     punctuation) AND carries a name="..." attribute. This keeps
    #     prose mentions like "Use <function> to declare" safe.
    content = re.sub(
        r'(?:(?<=^)|(?<=[\n\r.!?:]))[ \t]*'
        r'<function\b[^>]*\bname\s*=[^>]*>'
        r'(?:(?:(?!</function>).)*)</function>',
        '',
        content,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # 2. Unterminated reasoning block — open tag at a block boundary
    #    (start of text, or after a newline) with no matching close.
    #    Strip from the tag to end of string.  Fixes #8878 / #9568
    #    (MiniMax M2.7 leaking raw reasoning into assistant content).
    content = re.sub(
        r'(?:^|\n)[ \t]*<(?:think|thinking|reasoning|thought|REASONING_SCRATCHPAD)\b[^>]*>.*$',
        '',
        content,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # 3. Stray orphan open/close tags that slipped through.
    content = re.sub(
        r'</?(?:think|thinking|reasoning|thought|REASONING_SCRATCHPAD)>\s*',
        '',
        content,
        flags=re.IGNORECASE,
    )
    # 3b. Stray tool-call closers. (We do NOT strip bare <function> or
    #     unterminated <function name="..."> because a truncated tail
    #     during streaming may still be valuable to the user; matches
    #     OpenClaw's intentional asymmetry.)
    content = re.sub(
        r'</(?:tool_call|tool_calls|tool_result|function_call|function_calls|function)>\s*',
        '',
        content,
        flags=re.IGNORECASE,
    )
    return content
