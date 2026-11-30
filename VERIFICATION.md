# Verification — v0.3.0 preview (feature branch)

## Executed on 2026-11-30

Base: `43c4f37d1e138b9c54fdc0bc32aae53f0d703ae8` (GitHub main, includes the macOS package-data and cross-platform output-symlink fixes). Before changes: 45 tests passed. Actual tests on macOS arm64 26.7.3, CPU:

| Installed wheel environment | Complete pytest suite |
|---|---:|
| Python 3.14.6 / PyTorch 2.15.0 | 66 passed |
| Python 3.11.13 / PyTorch 2.7.1 | 66 passed |
| Python 3.11.13 / PyTorch 2.2.2 | 66 passed |

The environments are separate from the user's original TensorPath checkout; the 3.14 environment reuses installed test dependencies, the 3.11 venvs use their respective PyTorch versions. Imports verified from the noneditable wheel. The 3.14 run emits a PyTorch warning for absent NumPy; 2.2.2 emits its existing lazy-module warning. Neither failed the tests.

- Operator regressions: actual data-dependent branch, nested/shared/recursive calls, event limit, repeated and list inputs, multi-output, parameter-independent factories, empty and view storage identity, in-place/out/list writes, storage reassignment, scope resets, foreign-thread attribution guard, weak tensor lifetime, limits, failed capture cleanup, malformed provenance and v1/v2 queries.
- Standard wheel build + clean venv install with no optional packages, from a directory outside checkout: **PASS**. Found 11 bundled skills and the HTML resource; old and new trace queries and mixed-schema HTML export succeed without importing torch. Setuptools emits inherited license-table and explicit namespace-package-data notices; actual wheel resource checks pass.
- MCP stdio: **PASS**, both new query tools exercised alongside old tools, including mixed-schema visualization coverage and partial-status reporting. `doctor --protocol`: passed with 10 reported tools. No live Hermes configuration was changed; actual agent selection/skill compliance is not measured here.
- Browser: **PASS** on local headless Chrome with temporary profile, using the installed wheel and actual trace upload. Includes existing v1 replay/graph/filter/gradients/compare, v2 event filter/operator selection/alias links, malformed v2 rejection, offline request checks and narrow viewport, and existing literal-markup regression.
- Independent code review: found and fixed thread-local attribution, computed query field precedence, Python/JS coverage-field parity, and storage-write target bounds; regression tests included.
- CI remains configured for Linux/macOS/Windows × Python 3.10/3.12, with an additional minimum-PyTorch 2.2.2 CPU check. Each matrix job now builds/installs a wheel, exercises the new CLI and MCP doctor; Chromium smoke runs on Ubuntu 3.12. First PR CI run: all four Linux/macOS matrix jobs and the minimum-torch job passed; both Windows jobs exposed default-encoding test reads of UTF-8 HTML. The test reader now specifies UTF-8, without changing export behavior. Review the latest GitHub PR run before merge. No accelerator, compiled/distributed, large-model or real Hermes behavior was claimed tested.

## Historical v0.2.1 verification

## Executed checks

- Linux x86_64, Python 3.13, PyTorch CPU. `python -m pytest -q -rs`: **44 passed, 1 skipped**. Includes v0.2.0 regression tests, static inventory, scoped report creation, forward-only capture, setup preview/idempotence/conflict/rollback/SDK preflight, and output symlink rejection.
- Setup tests use temporary Hermes homes and simulate SDK availability when testing actual config writes. No real Hermes installation was changed. A copy of the supplied Hermes YAML was previewed and updated in a temporary directory with simulated SDK availability: the original backup was byte-identical, and parsed configuration values outside the TensorPath entry were equal before/after. Comments are preserved by round-trip YAML where supported; formatting may change. Conflicting TensorPath entries are fully replaced only with explicit `--replace` and backup.
- Built a wheel and installed it into a fresh venv without optional dependencies; confirmed ten bundled skills, no torch import, and successful Explorer HTML export.
- Chromium browser regression: selection, call hierarchy, replay, search, gradients, comparison, invalid input, literal hostile markup, no HTTP(S) requests, mobile viewport. The managed browser blocked `file://`; generated HTML was loaded via `set_content` instead.
- Original schema v1 and existing six MCP tool signatures retained. Two new tool wrappers and their underlying functions were implemented; stdio round-trip test includes new endpoints.

## macOS Integration Verification

Date: 2026-11-25

Environment:
- MacBook Air M5, 32GB unified memory
- macOS / Apple Silicon
- Hermes Agent
- LM Studio
- Shared Python virtual environment

Results:
- Pytest: 45 tests passed
- MCP stdio protocol: passed
- MCP tools: 8 discovered
- Sample traces: 6 available
- Hermes skill activation: user-verified
- Agent tool calling: user-verified
- Interactive HTML generation: user-verified

Remaining limitations:
- Large-scale model compatibility
- Distributed training
- Operator-level dataflow tracing
- Quantitative agent performance evaluation


Historical checks: [v0.2.0](docs/verification-v0.2.0.md), [v0.1.0](docs/verification-v0.1.0.md).
