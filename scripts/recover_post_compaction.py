#!/usr/bin/env python3
"""Canonical Core Rule 6 post-compaction transcript recovery tool.

Reads `<brain-dir>/.system_generated/logs/transcript_full.jsonl` (never the truncated
`transcript.jsonl`), extracts:
  1. ALL `USER_INPUT` records from line 0..EOF, completely untruncated (0 `[:N]` slicing),
     stripping only repetitive `<ADDITIONAL_METADATA>` local-time boilerplate while
     preserving `@[ITEM]` mentions.
  2. ALL `PLANNER_RESPONSE` records (both `thinking` and `content`, completely untruncated,
     plus compact `tool_calls` names) and `GENERIC` command/test/error outputs (strictly
     skipping raw `read_file`/`edit_file`/`write_file`/`update_focus`/`update_steps` source
     echoes and recursive prior-recovery command dumps) across the last `N` checkpoints
     window (default `2`: `cps[-2]..cps[-1]`, or `0..cps[-1]` if `< 2` checkpoints exist,
     or `0..EOF` if `0`).

Writes `<brain-dir>/<output-name>` (default `post_compaction_recovery.md`) and prints a
short receipt with exact `read_file` chunk ranges to stdout.

Used by: Every coordinator, swarm worker, and subagent immediately after context compaction
         (Core Rule 6 in `AGENTS.md`).
Calls:   Python standard library only (`argparse`, `json`, `pathlib`, `re`, `sys`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
USER_MENTION_RE = re.compile(r"(@\[[^\]]+\][^\n]*(?:\n[^\n<]+)?)", re.MULTILINE)
SYSTEM_MSG_RE = re.compile(r"<SYSTEM_MESSAGE>\s*(.*?)\s*</SYSTEM_MESSAGE>", re.DOTALL)
TRUNCATED_FILE_RE = re.compile(r"file://([^\s]+\.system_generated/steps/\d+/output\.txt)")
TRUNC_BOILERPLATE_RE = re.compile(
    r"^The tool's output was truncated due to being too long\.[^\n]*\n+"
    r"(?:Here is a preview with the middle of the output truncated:\n+)?",
    re.MULTILINE,
)
EXIT_CODE_RE = re.compile(r"Command exited with code (\d+)")

SKIP_ECHO_TOOLS = frozenset(
    {
        "read_file",
        "edit_file",
        "write_file",
        "update_focus",
        "update_steps",
        "list_plugin_accounts",
    }
)

PRIOR_RECOVERY_MARKERS = (
    "transcript_full.jsonl",
    "recover_post_compaction.py",
    "=== ALL USER_INPUT",
    "=== WINDOW ",
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract untruncated USER_INPUT (0..EOF) and last-2-checkpoint window "
            "PLANNER_RESPONSE + filtered GENERIC outputs from transcript_full.jsonl "
            "into <brain-dir>/post_compaction_recovery.md."
        )
    )
    parser.add_argument(
        "--brain-dir",
        "--path",
        "-p",
        dest="brain_dir",
        required=True,
        help="Absolute path to the agent's brain directory (<appDataDir>/brain/<conversation-id>).",
    )
    parser.add_argument(
        "--output-name",
        default="post_compaction_recovery.md",
        help="Output filename written inside --brain-dir (default: post_compaction_recovery.md).",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        default=2,
        help="Checkpoint span to recover (default: 2 => cps[-2]..cps[-1]). Must be >= 1.",
    )
    args = parser.parse_args(argv)
    if args.checkpoints < 1:
        parser.error("--checkpoints must be >= 1")
    return args


def extract_user_input(raw_content: str) -> str:
    """Return untruncated user request text (plus any @[ITEM] mentions), stripping boilerplate."""
    match = USER_REQUEST_RE.search(raw_content)
    if not match:
        return raw_content.strip()
    body = match.group(1).strip()
    tail = raw_content[match.end() :]
    mentions = [m.group(1).strip() for m in USER_MENTION_RE.finditer(tail)]
    if mentions:
        body = body + "\n" + "\n".join(f"[mentioned] {item}" for item in mentions)
    return body


def format_tool_call_compact(tc: dict[str, Any]) -> str:
    """Summarize one tool call compactly without dumping large arguments."""
    name = str(tc.get("name", "unknown"))
    args = tc.get("args")
    if not isinstance(args, dict):
        return name
    if name in ("read_file", "edit_file", "write_file"):
        path_val = str(args.get("Path", ""))
        short_name = pathlib.Path(path_val).name if path_val else ""
        if name == "read_file" and "StartLine" in args and "EndLine" in args:
            return f"{name}({short_name}:L{args['StartLine']}-{args['EndLine']})"
        return f"{name}({short_name})" if short_name else name
    if name == "run_command":
        summary = str(args.get("toolSummary", "")).strip()
        return f"{name}({summary})" if summary else name
    if name == "invoke_subagent":
        role = str(args.get("Role", "")).strip()
        model = str(args.get("Model", "")).strip()
        return f"{name}({role}, {model})" if role else name
    if name == "send_message":
        recip = str(args.get("Recipient", ""))[:8]
        return f"{name}({recip})" if recip else name
    return name


def strip_timestamps(text: str) -> str:
    """Remove repetitive harness Created At / Completed At prefix lines."""
    cleaned_lines = [
        ln
        for ln in text.splitlines()
        if not ln.startswith("Created At: ") and not ln.startswith("Completed At: ")
    ]
    return "\n".join(cleaned_lines).strip()


def compact_head_tail(text: str, head_lines: int, tail_lines: int, max_line_chars: int = 240) -> str:
    """Keep first/last non-empty lines for bulky exit=0 command outputs or huge system logs."""
    lines = [ln for ln in text.splitlines() if ln.strip() != ""]
    total = len(lines)
    if total <= head_lines + tail_lines + 2:
        selected = lines
    else:
        omitted = total - head_lines - tail_lines
        selected = (
            lines[:head_lines]
            + [f"... ({omitted} middle lines omitted) ..."]
            + lines[-tail_lines:]
        )
    out: list[str] = []
    for ln in selected:
        if len(ln) > max_line_chars:
            out.append(ln[:max_line_chars] + " ...")
        else:
            out.append(ln)
    return "\n".join(out)


def format_generic_record(
    line_idx: int,
    rec: dict[str, Any],
    paired_tc: dict[str, Any] | None,
) -> str | None:
    """Emit GENERIC command/test/error outputs while skipping raw read_file/edit_file echoes."""
    tool_name = str(paired_tc.get("name", "unknown")) if paired_tc else "unmatched"
    tool_args = paired_tc.get("args") if (paired_tc and isinstance(paired_tc.get("args"), dict)) else {}
    error_val = rec.get("error")
    raw_content = str(rec.get("content", ""))
    cleaned = strip_timestamps(raw_content)

    # Strictly skip raw read_file / edit_file / write_file / focus source echoes unless error.
    if tool_name in SKIP_ECHO_TOOLS and not error_val:
        return None

    # Skip recursive stdout from prior Rule 6 recovery commands.
    cmd_line = str(tool_args.get("CommandLine", ""))
    if tool_name == "run_command" and (
        any(marker in cmd_line for marker in PRIOR_RECOVERY_MARKERS)
        or any(marker in cleaned[:600] for marker in PRIOR_RECOVERY_MARKERS)
    ):
        summary = str(tool_args.get("toolSummary", "recovery command")).strip()
        return f"- `[run_command L{line_idx}: {summary}]` *(skipped prior recovery output)*"

    trunc_match = TRUNCATED_FILE_RE.search(cleaned)
    trunc_ref = f" (full: `{trunc_match.group(1)}`)" if trunc_match else ""
    body_cleaned = TRUNC_BOILERPLATE_RE.sub("", cleaned).strip()

    if tool_name == "run_command":
        summary = str(tool_args.get("toolSummary", "")).strip()
        ec_match = EXIT_CODE_RE.search(body_cleaned)
        exit_code = rec.get("exit_code")
        if exit_code is None and ec_match:
            exit_code = int(ec_match.group(1))
        is_failure = bool(error_val) or (exit_code is not None and exit_code != 0) or (
            "Traceback (most recent call last):" in body_cleaned
            or "error[E" in body_cleaned
            or "\nFAILED " in body_cleaned
        )
        header = f"- `[run_command L{line_idx} exit={exit_code}: {summary}]`{trunc_ref}"
        if is_failure:
            body = body_cleaned if len(body_cleaned) <= 3000 else compact_head_tail(body_cleaned, 15, 20)
            return f"{header}\n```text\n{body}\n```"
        if len(body_cleaned) <= 600:
            return f"{header}\n```text\n{body_cleaned}\n```"
        body = compact_head_tail(body_cleaned, 4, 5)
        return f"{header}\n```text\n{body}\n```"

    # Other non-echo tools (invoke_subagent, send_message, swarm, manage_task, errors).
    header = f"- `[{tool_name} L{line_idx}]`{trunc_ref}"
    if error_val:
        header += f" ERROR={error_val}"
    body = body_cleaned if len(body_cleaned) <= 800 else compact_head_tail(body_cleaned, 5, 5)
    return f"{header}\n```text\n{body}\n```"


def format_system_message(line_idx: int, rec: dict[str, Any]) -> str | None:
    """Keep concise subagent/system notifications without dumping multi-KB payloads."""
    raw_content = str(rec.get("content", ""))
    match = SYSTEM_MSG_RE.search(raw_content)
    inner = match.group(1).strip() if match else raw_content.strip()
    if len(inner) <= 600:
        return f"- `[SYSTEM_MESSAGE L{line_idx}]` {inner.replace(chr(10), ' ')}"
    first_line = inner.splitlines()[0][:240]
    return (
        f"- `[SYSTEM_MESSAGE L{line_idx}]` *(len={len(inner)} B; see transcript_full.jsonl line {line_idx})* "
        f"{first_line}"
    )


def recover_transcript(brain_dir: pathlib.Path, output_name: str, checkpoints_span: int) -> dict[str, Any]:
    transcript_path = brain_dir / ".system_generated" / "logs" / "transcript_full.jsonl"
    if not transcript_path.is_file():
        raise FileNotFoundError(
            f"Full transcript not found at {transcript_path} "
            "(never fall back to truncated transcript.jsonl)."
        )

    records: list[dict[str, Any]] = []
    checkpoint_indices: list[int] = []
    user_inputs_all: list[tuple[int, str, str]] = []

    with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, raw_line in enumerate(fh):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                records.append({"type": "MALFORMED", "raw_len": len(raw_line)})
                continue
            records.append(rec)
            rec_type = rec.get("type")
            if rec_type == "CHECKPOINT":
                checkpoint_indices.append(idx)
            elif rec_type == "USER_INPUT":
                created_at = str(rec.get("created_at", ""))
                body = extract_user_input(str(rec.get("content", "")))
                user_inputs_all.append((idx, created_at, body))

    total_records = len(records)
    if len(checkpoint_indices) >= checkpoints_span:
        win_start = checkpoint_indices[-checkpoints_span]
        win_end = checkpoint_indices[-1]
    elif len(checkpoint_indices) >= 1:
        win_start = 0
        win_end = checkpoint_indices[-1]
    else:
        win_start = 0
        win_end = total_records

    out_lines: list[str] = []
    def emit(text: str = "") -> None:
        if text == "":
            out_lines.append("")
        else:
            out_lines.extend(text.splitlines())

    emit("# Post-Compaction Recovery Snapshot (Core Rule 6)")
    emit("")
    emit(f"- **Source:** `{transcript_path}` (`{total_records}` JSONL records)")
    emit(f"- **Checkpoints ({len(checkpoint_indices)}):** `{checkpoint_indices}`")
    emit(
        f"- **Recovered Window (last {checkpoints_span} checkpoints):** `lines {win_start}..{win_end}` "
        f"(`{win_end - win_start}` records; `0` character slicing on `USER_INPUT` or `PLANNER_RESPONSE`)"
    )
    emit("")

    # Section 1: ALL USER_INPUT from line 0..EOF, completely untruncated.
    sec1_start_line = len(out_lines) + 1
    emit(f"## Section 1 — All USER_INPUT Records (`0..EOF`, {len(user_inputs_all)} total, Untruncated)")
    emit("")
    for turn_num, (line_idx, _created_at, body) in enumerate(user_inputs_all, 1):
        body_lines = body.splitlines() or [""]
        if len(body_lines) == 1:
            emit(f"- **U{turn_num} [L{line_idx}]:** {body_lines[0]}")
        else:
            emit(f"- **U{turn_num} [L{line_idx}]:** {body_lines[0]}")
            for extra in body_lines[1:]:
                emit(f"  {extra}")
    emit("")
    sec1_end_line = len(out_lines)

    # Section 2: Chronological window cps[-N]..cps[-1].
    sec2_start_line = len(out_lines) + 1
    emit(
        f"## Section 2 — Last {checkpoints_span} Checkpoints Window (`L{win_start}..L{win_end}`, Untruncated Reasoning + Filtered Command Receipts)"
    )
    emit("")

    planner_count = 0
    generic_kept = 0
    generic_skipped = 0
    system_count = 0
    pending_tool_calls: list[dict[str, Any]] = []

    for idx in range(win_start, win_end):
        rec = records[idx]
        rec_type = rec.get("type")

        if rec_type == "CHECKPOINT":
            emit(f"--- **CHECKPOINT L{idx}** ---")
            emit("")
            pending_tool_calls = []
            continue

        if rec_type == "USER_INPUT":
            pending_tool_calls = []
            body = extract_user_input(str(rec.get("content", "")))
            emit(f"### `[USER_INPUT L{idx}]`")
            emit(body)
            emit("")
            continue

        if rec_type == "PLANNER_RESPONSE":
            planner_count += 1
            raw_tcs = [
                tc for tc in (rec.get("tool_calls") or []) if isinstance(tc, dict)
            ]
            pending_tool_calls = list(raw_tcs)
            compact_tcs = ", ".join(format_tool_call_compact(tc) for tc in raw_tcs)
            thinking = str(rec.get("thinking") or "").strip()
            content = str(rec.get("content") or "").strip()

            tc_suffix = f" tools=[{compact_tcs}]" if compact_tcs else ""
            emit(f"### `[PLANNER_RESPONSE L{idx}]`{tc_suffix}")
            if thinking:
                emit("**[THINKING]**")
                emit(thinking)
            if content:
                emit("**[CONTENT]**")
                emit(content)
            emit("")
            continue

        if rec_type == "GENERIC":
            paired_tc = pending_tool_calls.pop(0) if pending_tool_calls else None
            formatted = format_generic_record(idx, rec, paired_tc)
            if formatted is None:
                generic_skipped += 1
            else:
                generic_kept += 1
                emit(formatted)
                emit("")
            continue

        if rec_type == "SYSTEM_MESSAGE":
            formatted_sys = format_system_message(idx, rec)
            if formatted_sys is not None:
                system_count += 1
                emit(formatted_sys)
                emit("")
            continue

    sec2_end_line = len(out_lines)

    # Note any post-checkpoint tail records (current turn).
    tail_user_lines = [
        idx
        for idx in range(win_end + 1, total_records)
        if records[idx].get("type") == "USER_INPUT"
    ]
    if tail_user_lines:
        emit(f"## Post-Checkpoint Tail (`L{win_end + 1}..L{total_records - 1}`)")
        emit("")
        for idx in tail_user_lines:
            body = extract_user_input(str(records[idx].get("content", "")))
            emit(f"### `[CURRENT USER_INPUT L{idx}]`")
            emit(body)
            emit("")

    output_path = brain_dir / output_name
    final_text = "\n".join(out_lines).rstrip() + "\n"
    output_path.write_text(final_text, encoding="utf-8")

    # Compute exact read_file chunk ranges (<= 750 lines and <= 42000 bytes each).
    chunks: list[tuple[int, int]] = []
    chunk_start = 1
    chunk_bytes = 0
    chunk_lines = 0
    for line_no, line_str in enumerate(out_lines, 1):
        line_bytes = len(line_str.encode("utf-8")) + 1
        if chunk_lines > 0 and (chunk_lines >= 750 or chunk_bytes + line_bytes > 42000):
            chunks.append((chunk_start, line_no - 1))
            chunk_start = line_no
            chunk_bytes = 0
            chunk_lines = 0
        chunk_bytes += line_bytes
        chunk_lines += 1
    if chunk_lines > 0:
        chunks.append((chunk_start, len(out_lines)))

    return {
        "output_path": str(output_path),
        "total_records": total_records,
        "checkpoints": checkpoint_indices,
        "window": [win_start, win_end],
        "user_inputs_total": len(user_inputs_all),
        "planner_responses_in_window": planner_count,
        "generic_kept": generic_kept,
        "generic_skipped": generic_skipped,
        "system_messages_in_window": system_count,
        "output_lines": len(out_lines),
        "output_bytes": len(final_text.encode("utf-8")),
        "section1_lines": [sec1_start_line, sec1_end_line],
        "section2_lines": [sec2_start_line, sec2_end_line],
        "read_chunks": chunks,
    }


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    brain_dir = pathlib.Path(args.brain_dir).expanduser().resolve()
    if not brain_dir.is_dir():
        print(f"ERROR: --brain-dir does not exist or is not a directory: {brain_dir}", file=sys.stderr)
        return 1
    try:
        stats = recover_transcript(brain_dir, args.output_name, args.checkpoints)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    chunk_str = ", ".join(f"L{a}-L{b}" for a, b in stats["read_chunks"])
    print(f"Wrote: {stats['output_path']}")
    print(
        f"Lines: {stats['output_lines']} | Bytes: {stats['output_bytes']} | "
        f"Checkpoints: {len(stats['checkpoints'])} | Window: L{stats['window'][0]}..L{stats['window'][1]}"
    )
    print(
        f"Section 1 (All USER_INPUT, n={stats['user_inputs_total']}): "
        f"L{stats['section1_lines'][0]}-L{stats['section1_lines'][1]}"
    )
    print(
        f"Section 2 (Window PLANNER={stats['planner_responses_in_window']}, "
        f"GENERIC kept={stats['generic_kept']} skipped={stats['generic_skipped']}, "
        f"SYS={stats['system_messages_in_window']}): "
        f"L{stats['section2_lines'][0]}-L{stats['section2_lines'][1]}"
    )
    print(f"read_file chunks (<=750L / <=42KB): {chunk_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
