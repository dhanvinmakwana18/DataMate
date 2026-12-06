# AGENTS.md — DataMate Working Rules

Project-specific rules for any human or AI agent working in this repository.
Established 2026-12-05.

## Working rules

1. **Plan first.** Plan every task in plain language and wait for explicit approval before writing any code.
2. **One task per session.** Do one task, then stop and report.
3. **Never edit `.env`. Never delete or weaken a test** to make it pass. A failing test is information, not an obstacle.
4. **No claims without evidence.** Never claim something works without showing the command and its output. Anything not shown is marked **Unverified**.
5. **No scorecards or winners without a test.**
6. **DataMate is a local-first data science platform.** RAG (Syntera) is optional and is not the product.
7. **The Coder and Executor agents stay disabled** until `datamate/core/agent/tools/python_repl.py` is wired to `sandbox_runner.py` and tested.
8. **The README verification table must have an Evidence column** stating the exact command/output that backs each claim.
