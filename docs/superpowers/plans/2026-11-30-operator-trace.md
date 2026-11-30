# Operator Trace Implementation Plan

**Goal:** Add optional bounded dispatch observation and tensor provenance throughout existing TensorPath interfaces.

**Architecture:** Capture mode and weak identity registry produce schema 2 records; storage validation and read-only analysis stay torch-free; UI uses validated embedded JSON and text-only DOM operations.

**Tech Stack:** Python 3.10+, PyTorch >=2.2,<3, MCP v1, HTML/JS, pytest, setuptools.

**Spec:** `docs/superpowers/specs/2026-11-30-operator-trace-design.md`

## Global constraints
Default schema 1. No raw tensor data or Python addresses, no model execution from MCP, no overwrite/symlink regression. Work on feature branch only. Keep ResearchSpec out of scope.

## Tasks
- [x] Test and implement eager operator recorder, identity, aliases, writes, multiple outputs, scope and cleanup/bounds (`tests/test_operators.py`, `recorder.py`, `operators.py`).
- [x] Test/implement v2 validation and old reader behavior (`store.py`, `operator_schema.py`, tests), including malformed references/unknown schema.
- [x] Test/implement paginated operator and tensor dataflow queries, CLI, real stdio MCP and doctor (`analyzer.py`, `cli.py`, `server.py`, `doctor.py`, tests).
- [x] Add Explorer tab and browser tests, verify old files, hostile strings, bounds, offline and mobile (`web/explorer.html`, `tests/browser_smoke.py`).
- [x] Update bundled skills, docs, example, version metadata, CI and wheel smoke. Run new tests and full suite; verify installed wheel from outside source checkout; review diff and report.

## Review focus
- In-place/out mutation through a view must distinguish possible alias impact from exact producer.
- Multiple outputs and repeated references must preserve each path and tensor identity.
- Out-of-scope writes between calls must not link stale provenance; failure/limit must be explicit; no strong activation retention.
- Schema v1 stays readable; malformed v2 references must be rejected, including browser uploads.
- Wheel must ship HTML and new skill; existing symlink guard and no-torch MCP process remain intact.
