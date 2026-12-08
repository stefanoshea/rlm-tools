---
name: rlm-explore
description: Explore large codebases inside a confined Python sandbox (`rlm-tools`) instead of dumping raw files into context. Use for broad cross-repo searches, counting or aggregating patterns across many files, multi-hop call tracing, or read-only inspection of untrusted repositories.
---

Use native read/grep tools for a single known file or narrow lookup. Open an `rlm-tools` session when raw search matches or multi-file reads would bloat context, or when inspecting an untrusted repository in an OS-confined read-only sandbox.

## Calling RLM Tools (JS REPL)

When calling from a JavaScript REPL, **tool names contain hyphens — ALWAYS use bracket notation (`tools["..."]`), NEVER dot access or underscore names**. Responses are single-level objects (no `JSON.parse` needed):

```js
const s = await tools["mcp__plugin_rlm-tools_rlm-tools__rlm_start"]({
  path: "/abs/repo/path",
  query: "task summary",
  code: "print(tree('.', max_depth=2))",
});
const r = await tools["mcp__plugin_rlm-tools_rlm-tools__rlm_execute"]({
  session_id: s.session_id,
  code: "print(grep_summary('pattern', exclude_tests=True))",
  end_session: true,
});
```

## Workflow

1. **Start one session** with `rlm_start(path, query, code=...)` using the absolute repository root (or pass `extra_paths=[...]` for multi-repo sessions, accessed via `@<alias>/...` or absolute paths). Keep `include_guidance=False` and `include_metadata=False` for compact startup, and optionally pass an initial `tree()` / `grep_summary()` script in `code=` to save a turn. Check `available_functions` in the response (external model helpers appear only when all roots are enabled in `RLM_EXTERNAL_ROOTS`). Keep the default `max_llm_calls=300` on `rlm_start` (covers up to ~64 items at ~3–4 LLM calls per child); only pass a higher `max_llm_calls ≈ 4×N` when `4×N > 300`, and never lower it below `300` for audits. If `other_open_sessions_info` appears, close stale sessions you started when done.
2. **Batch 3–5+ operations per `rlm_execute` call.** Orient with `tree()` or a wide case-insensitive `grep_summary(..., exclude_tests=True)`, filter candidates in Python, and inspect surviving files with `outline(path, parent=None)` (classes and functions include `start_line`, `end_line`, `line_span`, `parent`/`depth` where `parent=None` and `depth=0` mark module-level defs, decorators, fields, and `methods`), `enclosing(path, line)`, `find_assignments(path, target)`, line-sliced `read_file(path, start_line=..., end_line=..., numbered=True)`, `read_files()`, or `grep_read()`. Print only distilled findings — or call `rlm_finalize(value)` for structured output. Variables and file reads persist across `rlm_execute` turns; if printed stdout is truncated, call `print(page_output())` (or slice `_last_stdout`) in follow-up calls.
3. **Route semantic vs. computable work:**
   - **Computable counts, lists, and line spans:** Compute directly in sandbox Python using `outline()`, `enclosing()`, and `find_assignments()` (do not delegate exact counts to sub-LLMs or hand-parse Python indentation).
   - **Many-item semantic judgement audits** (e.g. auditing 20+ tools, endpoints, or handlers against descriptions or specs): Do **not** try to read or grep-skim all items in parent Python (that drops subtle bugs). Enumerate all items, exact relative paths, and line spans with `outline()` in Python and dispatch **one child per item** via `rlm_recurse_batched()` (children can read code) when listed in `available_functions`; use `llm_query()` / `llm_query_batched()` only when the full context is already in the prompt. Give each child the exact relative file path and line span (from `outline()`), not pasted text, and instruct it to return structured `{item, claim, file_line, evidence}` JSON so the parent can verify cited lines in code. Watch for `[BUDGET_EXHAUSTED]` / `budget_exhausted: true` on child results (split large files/items if a child hits its tool-output budget); default `max_llm_calls` (`300`) covers up to ~64 items (`≈ 4×N`). `rlm_recurse_batched(prompts)` returns `list[str]` aligned with `prompts` and preserves completed items if a batch approaches the deadline (or pass `timeout_seconds=` up to `600` on `rlm_execute`); if a later print or parsing line raises an error after `rlm_recurse_batched` returns, any variable assigned before the error persists in session state, so inspect that variable instead of re-calling `rlm_recurse_batched`. `rlm_recurse_batched()` keeps children read-only/sandboxed, works in clients without subagents, and avoids concurrent-subagent limits. (In Claude Code without `RLM_EXTERNAL_ROOTS`, delegate independent sub-questions in parallel to the bundled `rlm-explorer` subagent; note `RLM_SUB_PROVIDER=claude-cli` defaults `execution_timeout_seconds` to `300`.)
4. **Close the session** by passing `end_session=True` on your final `rlm_execute` call (or calling `rlm_end(session_id)`) once every required fact is verified from sandbox output.

## Boundaries & Gotchas

- **RE2 regex & search filters:** `grep`, `grep_summary`, and `grep_read` use linear-time RE2 (no lookarounds or backreferences); pass `fixed_string=True` for literal matching without escaping, `exclude_tests=True` / `exclude=[...]` to skip noisy dirs/files, and `max_per_file=...` (`grep_summary` defaults to `20`). When a pattern needs Python `re` features, narrow candidates first and run `re` inside the worker on bounded `read_file()` slices.
- **Truncation:** Watch for `TRUNCATED` banners or `truncated: true` fields; narrow `path` or add `exclude=`/`exclude_tests=True` rather than treating truncated output as exhaustive. Explicit `grep(..., max_matches=N)` caps results at `N` without raising; workspace limits raise unless `allow_partial=True`.
- **Scan filtering vs. read-only isolation:** Directory scans, greps, `tree()`, and `glob_files(pattern)` honour `.gitignore`, skip binary files, and auto-skip vendor dirs (`vendor`, `third_party`) and large data/lock files (> 512 KiB `.json`/`.jsonl`, lockfiles, `.min.js`/`.map`); pass `include_ignored=True` (or target `path="vendor/..."` directly) to include them, and direct `read_file`/`read_files`/`outline`/`enclosing`/`find_assignments` still work on known paths. Enforced read-only isolation blocks symlinks, hardlinks, `.git`, `.npmrc`, `.pypirc`, `.netrc`, `settings.local.json`, `.mcp.local.json`, and `.env*` secrets (except `.env.example`/`.sample`/`.template`) across all helpers. Switch to native edit tools once exploration is complete and edits are needed.
- **Sandbox globals & blocked builtins:** `re`, `json`, `collections`, and `math` are pre-imported; 1-arg `type()` and read-only `.__name__` are allowed. `dir()`, `getattr()`, `str.format()`, and other `_`/`__dunder__` attribute access remain blocked — use `isinstance()` and f-strings instead.
