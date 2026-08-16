### 1.1 Already in place (don't re-propose)

- `finish_reason` is **not** stored in the history dict (`L474-477`) — the
  caller reads it from the return value only. Good; keep it that way.
- `MAX_TOOL_ROUNDS = 100` (≈`L1299`) caps tool-calling rounds per turn — an
  indirect context guard (a looping model can't grow history forever).
- `read_file` already supports `start_line`/`end_line` **chunked reads**
  (`tools.py L151`); the model is told to use ranges. Whole-file reads are
  still unbounded (see 2.8).
- `notes.txt` persistence exists in `tools.py` (`save_note` `L513`,
  `read_notes` `L531`) and is now **registered in the chat role's tool list**
  (`AGENT_ROLES`, `L234-292`) — see 2.9.

---

## 2. Proposed solutions

### 2.1 (Quick win) Stop re-sending `reasoning_content`

The reasoning is only needed for live display (it arrives via the
`on_reasoning` callback and is rendered by `_log_reasoning`). The returned
dict's `reasoning_content` is never read again — so drop it **inside `_chat()`**
(before it can reach any caller), not at the append site:

```python
# in _chat(), right before `return message, finish_reason`:
message.pop("reasoning_content", None)
```

Add a comment explaining *why* (DeepSeek docs: don't pass thinking back).

Belt-and-suspenders: also `message.pop("reasoning_content", None)` in
`_run_agent_turn()` right before `msgs.append(message)` (≈`L1321`), so a
future caller of `_chat()` can't reintroduce it. A unit test can pin this
down (see §4).

**Cost:** ~10 minutes, zero behavior change. **Do this first.**

### 2.2 (Quick win) Set `max_tokens` explicitly per variant

Add to the request body in `_chat()` (≈`L367-379`):

```python
# Reserve a sane output budget; thinking eats into it.
_MAX_OUTPUT_TOKENS = {
    "off": 4096,
    "low": 8192,
    "high": 16384,
    "max": 32768,
}
body["max_tokens"] = _MAX_OUTPUT_TOKENS.get(REASONING_VARIANT, 8192)
```

This makes truncation behavior deliberate instead of API-default-accidental.
Revisit the values once 2.4 gives real usage numbers.

### 2.3 (Quick win) Raise the streaming timeout for reasoning variants

```python
timeout = 300 if REASONING_VARIANT != "off" else 60
```

Or make it an env var `AGENT_STREAM_TIMEOUT` (default 60 / 300 per variant) —
env var is strictly better: users on slow links can raise it without a code
edit.

### 2.4 Token accounting

Capture `usage` from the stream. DeepSeek returns a final chunk with usage
when the request sets `stream_options={"include_usage": True}`. In `_chat()`:

```python
body["stream_options"] = {"include_usage": True}
```

**Gotcha — the usage chunk has NO `choices`.** The current stream loop does
`delta = chunk["choices"][0].get("delta")` unconditionally (≈`L392`), so it
would `KeyError` on the usage-only final chunk. Guard it:

```python
# in the stream loop:
if chunk.get("choices"):            # normal chunks
    delta = chunk["choices"][0].get("delta") or {}
    # ... existing content / reasoning / tool_calls / finish_reason handling ...
if chunk.get("usage"):              # final chunk (stream_options only)
    usage = chunk["usage"]          # prompt_tokens, completion_tokens, total_tokens
```

Then:

- keep a per-role running counter (`self._tokens_used[role] += usage["total_tokens"]`);
- show it in the header subtitle next to the tk/s readout (e.g. `· 12.3k tok`);
- warn in the log when a role's history crosses ~80% of the 1M window.

Note: the usage chunk may arrive *after* the last content chunk but *before*
`[DONE]` — the `break` on `[DONE]` (`L399`) is fine, just make sure the usage
branch runs before it.

### 2.5 Sliding-window truncation per role (the baseline strategy)

After each turn, trim each role's history to a **token budget** instead of a
message count (message counts are misleading — one tool result can dwarf ten
answers).

```python
HISTORY_BUDGET_TOKENS = 64_000  # per role; tunable via env var

def _trim_history(msgs: list) -> list:
    """Drop oldest non-system messages until under the token budget."""
    budget = HISTORY_BUDGET_TOKENS
    # cheap heuristic already used in the app: chars / 4 ~= tokens.
    # content can be None (assistant messages with only tool_calls) — guard it.
    def _tokens(m):
        return len(m.get("content") or "") / 4

    # Never drop msgs[0] (the system message) and never drop the LAST message
    # (the current turn's user input / tool result).
    while sum(_tokens(m) for m in msgs) > budget and len(msgs) > 2:
        msgs.pop(1)
    return msgs
```

Call it at the end of `_run_agent_turn()` on `self._role_messages[role]`.

Properties:

- Simple, deterministic, no extra API calls.
- Old turns disappear entirely — the model loses them (acceptable for chat,
  less ideal for long multi-step work).
- Budget is per role: the editor's budget can differ from chat's if needed.

### 2.6 Summarization / compaction (the upgrade path)

When a role's history exceeds a threshold, **compress old turns into a summary
message** instead of dropping them. Pattern:

1. Keep the system message + the last `KEEP_LAST = 12` messages verbatim.
2. Take everything older than that and send it to the model with a cheap call
   (reasoning off, small `max_tokens`, e.g. 1024):

   ```
   system: "You are a memory compressor. Summarize the conversation below
   into a compact memory block: goals, decisions, files touched, open
   questions, constraints. No fluff."
   ```

3. Replace the old turns with `{"role": "system", "content": "Memory: <summary>"}`.

Trade-offs:

- + model keeps working context across long sessions; the summary is
  re-injectable into all four role histories (shared memory).
- − one extra API call per compaction, and summaries can drift/lose detail.
- Mitigation: keep recent turns verbatim (they matter most), compact only when
  over budget, and cap summary length.

Suggested trigger: compact a role's history when it exceeds `COMPACT_THRESHOLD
= 96_000` tokens; after compaction it lands back under ~48k. The summary
message should be exempt from 2.5's trimming (it's a system message — the
"never drop msgs[0]" rule needs extending to "never drop system messages").

### 2.7 Multi-agent mode: bound the revision loop context

In `_execute_plan()` (≈`L1228-1253`) the revision loop feeds the *full*
previous editor output and reviewer feedback back into `editor_input` each
round (`L1247-1253`), and the reviewer's input re-sends the whole plan too.
After a couple of revisions this grows linearly. Fixes:

- only include the **latest** round's editor output + reviewer feedback (not
  the accumulated history);
- keep per-role budgets (2.5) so old rounds age out of the editor's history;
- optionally cap revision rounds (already `REVISION_LIMIT = 2` — keep it);
- the reviewer's input (`f"Plan:\n{plan}\n\nEditor changes:\n{editor_out}"`,
  ≈`L1240`) re-sends the plan every round — acceptable (it's short) but could
  reference the plan by ID once plans get long.

### 2.8 Cap tool-result sizes (in `tools.py`)

✅ **Done:** `read_file` line-range chunking (`tools.py L151`) — the model is
already instructed to read in ranges.

⏳ **Remaining:**

- `read_file`: whole-file reads are still unbounded — add a size limit
  (e.g. 64 KB) and return
  `"File too large (N bytes, max 65536). Read it in chunks or use run_shell
  with head/tail."`
- `load_skill`: truncate skill content to ~8 KB with a marker, like
  `execute_shell` does. **Also remove the double injection** in
  `_run_agent_turn()` (≈`L1396-1398`): the system-message copy is redundant
  with the tool result and doubles the cost of every skill load.

Shell output is already truncated (4000 chars) — keep that.

### 2.9 (Nice to have) Persistent long-term memory

✅ **Done:** `save_note`/`read_notes` (`tools.py` `L513`/`L531`) are now
**registered in the chat role's tool list** (`AGENT_ROLES["chat"]`, `L234`) —
the model can persist short notes to the local `notes.txt` (written
immediately, no confirmation) and read them back within the session.

⏳ **Remaining:** add a `memory` tool that stores 2.6's compacted summaries
to disk, so context survives `/new` and restarts. Low priority.

---

## 3. Recommended implementation order

| # | Change | Effort | Risk | Status |
|---|--------|--------|------|--------|
| 1 | Strip `reasoning_content` from history (2.1) | minutes | none | done |
| 2 | Set `max_tokens` per variant (2.2) | minutes | none | not done |
| 3 | Raise timeout for reasoning variants (2.3) | minutes | none | not done |
| 4 | Token accounting + header readout (2.4) | ~1h | low | not done |
| 5 | Sliding-window budget per role (2.5) | ~1h | low | not done |
| 6 | Cap `read_file`/`load_skill` sizes + kill double injection (2.8) | ~30min | low | half done |
| 7 | Bound revision-loop handoffs (2.7) | ~30min | low | not done |
| 8 | Summarization/compaction (2.6) | ~half day | medium | not done |
| 9 | Persistent memory (2.9) | later | — | partially done |

Items 1–3 are safe, isolated, and deliver most of the win (they stop the
biggest waste). Items 4–7 give hard guarantees and visibility. Item 8 is the
feature-level solution for long sessions.

## 4. Testing notes

- The existing suite (`tests/`) monkeypatches `tools.EDIT_ROOT`; the new logic
  lives in `agent_ds_tui.py`, which is currently untested. Extract
  `_trim_history` (and the summarization trigger) into pure, importable
  functions so they can be unit-tested without the TUI.
- Test cases:
  - history trims to budget;
  - system message never dropped; **system-message exemption also applies to
    2.6 summaries**;
  - last (current-turn) message never dropped;
  - messages with `content=None` (assistant tool-call messages) don't crash
    the heuristic;
  - `reasoning_content` never present after append (2.1);
  - `_chat()` survives a usage-only chunk with no `choices` (2.4);
  - compaction keeps `KEEP_LAST` messages verbatim.

## 5. Changelog

- **2025-XX-XX** — Implemented 2.1: `_chat()` now strips `reasoning_content`
  from the returned message (and `_run_agent_turn()` pops it again at the
  append site), so the chain-of-thought is never re-sent in history; pinned
  by `TestChatStripsReasoning` in `tests/test_ui.py`. *(update the date)*
- **2025-XX-XX** — Rewrote with code anchors, added findings (double
  `load_skill` injection, existing `MAX_TOOL_ROUNDS`/`finish_reason` guards),
  fixed the 2.4 usage-chunk gotcha, hardened 2.5's snippet, added status
  tracking + changelog. *(update the date)*
- **2025-XX-XX** — Dead-code cleanup (2.9): wired `save_note`/`read_notes`
  into the chat role's tool list + system prompt; removed the unused module
  globals `_FUNCTIONS`/`TOOLS`/`available_functions`/`prompt_tools` and the
  dead `calculate_total` tool (superseded by `calculate`). *(update the date)*
- **2025-XX-XX** — Branding: dropped the stale Ollama/Qwen references across
  `tools.py`/`tool.py`/`search.py`/`agent_ds_tui.py`;
  `Tool.to_ollama_schema()` renamed to `Tool.to_schema()`. *(update the date)*
- **2025-XX-XX** — `list_files` rewritten: lists files AND directories (dirs
  marked with '/'), sorted, with `recursive`/`max_results` options and
  `_SKIP_DIRS` pruning (same caps as grep/find_files). *(update the date)*