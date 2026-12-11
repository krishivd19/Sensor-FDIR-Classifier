# Contributing to `adcs-sim`

Thank you for contributing to `adcs-sim`.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Non-Negotiable Architecture Rules

1. **Structural Truth / Estimate Separation:** Controllers, momentum management, and `ModeManager` accept `Estimate` only — never `TruthState`.
2. **Conventions First:** Read [docs/conventions.md](docs/conventions.md) before modifying frames, quaternions, or actuator signs. Scalar-first Hamilton `[w, x, y, z]` (`q` maps Inertial -> Body), reaction-wheel momentum `h_w` in Body frame, strict SI internally.
3. **Config-Driven Parameters:** Do not hardcode spacecraft, orbit, sensor, actuator, or control constants in Python modules; add typed fields with explicit unit suffixes (e.g., `_kg`, `_Nm`, `_deg_s`, `_Am2`) to [adcs_sim/config/schema.py](adcs_sim/config/schema.py).
4. **Deterministic Randomness:** Pass `np.random.Generator` explicitly; never use global `np.random` or Python `random`.
5. **Documentation & Tests:** Add derivations/assumptions to [docs/theory.md](docs/theory.md) and unit tests in `tests/`.

## Checks Before Opening a Pull Request

```bash
ruff check adcs_sim tests
mypy adcs_sim tests
pytest -k "not test_12_orbit_momentum_bounded" --cov=adcs_sim --cov-report=term-missing
adcs-sim validate adcs_sim/config/presets/1U.yaml
adcs-sim validate adcs_sim/config/presets/3U.yaml
```
