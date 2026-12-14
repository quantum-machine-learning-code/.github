# AGENTS.md — quantum-machine-learning-code (.github)

> **Organization mission**: Reproducible quantum–classical ML baselines — measured, not marketed. This `.github` repo hosts the organization landing profiles (`profile/README.md`, `profile/README_EN.md`), visual assets (`assets/`), and shared cross-repo governance contracts for `quantum-mnist` and `quantum-llm`.

## Pointers (Follow On Demand)

- `profile/README.md` & `profile/README_EN.md` — Bilingual org landing pages (must remain structurally mirrored).
- `assets/render_assets.py` — Cross-platform headless SVG-to-PNG renderer (honors `QML_HEADLESS_BROWSER` / `PATH`).
- Child repos: `quantum-mnist/AGENTS.md` & `quantum-llm/AGENTS.md` — Repo-specific invariants and verification commands.

## Organization-Wide Invariants

1. **Three-Regime discipline & anti-hype voice**: Always separate **Regime I** (classical dequantized / matched controls), **Regime II** (classical templates ported onto VQCs), and **Regime III** (zero-wrapper quantum-native algorithms). Never overclaim hardware speedup from CPU statevector or polynomial 1D MPS simulations.
2. **Evergreen org profile (zero churn coupling)**: Keep `profile/README*.md` human-readable — no raw internal code variable dumps, no round/audit release chatter, no hardcoded downstream test counts, and consistent significant-figure rounding.
3. **Mathematical & statistical precision**:
   - Always state the unit-sphere domain `x_hat = x / ||x||_2` for the single-copy `AmplitudeEmbedding` quadraticity ceiling.
   - Distinguish global depolarizing / readout `BitFlip` (strict uniform scaling, sign-preserving analytically) from interleaved local 2Q depolarizing (weight-dependent decay that can flip near-boundary predictions).
   - Never emit `p = 0.0` on small-`n` zero-variance separation; both child repos enforce exact sign-flip permutation floors (`0.0625` two-sided / `0.03125` one-sided at `n = 5`) via `qml_lab/stats.py`.
   - Maintain unified editable install commands (`pip install -e ".[dev]"`) across all docs.
4. **Hygiene**: Zero host-specific absolute paths, personal paths, or machine-local kernel strings in any tracked file. Never `git push` unless explicitly instructed.

## Verification Commands

```bash
python3 -m py_compile assets/render_assets.py
ruff check .
```
