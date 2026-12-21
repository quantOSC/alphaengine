# Changelog

All notable changes to `alphaengine` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to Semantic Versioning (with computed golden values
treated as part of the public contract).

## [3.0.0] - 2026-12-21

### 3.0.0 output changes

- Recompute studies before comparing results across major versions. Keep 2.0.5 for exact historical replay.
- Risk parity is invariant to covariance scaling. Backtests mark positions at the execution clock and account for cash, borrow and costs. Walk-forward tests preserve out-of-sample boundaries.
- Correct trial adjustment, variance and tie handling, date alignment, option sensitivities, process calibration and stress conventions. Missing observations stay distinct from zero.
- Add an optional offline MCP server and portable computation receipts. The local server exposes deterministic tools only. Hosted workspace access requires a Firm entitlement.

## [2.0.5] - 2026-11-16

### Fixed
- **PyPI release provenance (`.github/workflows/publish.yml`):** Restored PEP 740 digital provenance attestations (`pypi-attestations` signing under ambient GitHub OIDC identity and `twine upload --attestations`) while retaining GitHub-owned actions only, resolving the PyPI "Loss of provenance" warning from `2.0.4`.

## [2.0.4] - 2026-11-11

### Fixed
- **Sync push chunking (`sync/__init__.py`):** `ae push` splits outbound sync payloads into ordered batches (`ideas -> runs -> studies -> trial_events`) capped at weight 60 (max 30 items) to eliminate the 30-second rewrite proxy timeout (`HTTP 500`). Aggregates per-batch item acknowledgments, retries transient 502/503/504 errors once, and scrubs internal hosts and HTML error bodies.
- **Security hardening & path containment:** Added `_SafeRedirectHandler` and `safe_urlopen` to strip credentials on cross-origin redirects and block HTTPS-to-HTTP downgrades. Hardened `check_signal_source` to block AST dunder chains, `getattr`/`setattr`, and file/network I/O attributes. Added `validate_safe_id` and relative path checks across CAS objects, pulled runs, `cmd_trace`, and MCP account tools. Guarded `verify_study_file` against unprompted external module imports without `--allow-code`.
- **CLI & MCP registry alignment:** Unified parameter aliases and NaN-safe JSON serialization across all 25 MCP tools. Fixed duplicate sweeps in `demo`, added `--json` support across `demo`, `log`, `show`, `diff`, `data`, and `seal`, and added offline local execution fallback in interactive TUI.

## [2.0.3] - 2026-11-09

### Fixed
- **Sync host:** `ae pull` and `ae push` use the public firm API. A saved internal host is replaced and is not printed. A slow answer is retried once.

## [2.0.2] - 2026-11-09

### Fixed
- **Portal remote:** `ae remote add quantos` with no URL stores the firm API. A saved `qosai.app` or `api.qosai.app` remote is replaced on the next `pull`, `push`, or `remote add`, because that host does not resolve and is not the sync API.

### Changed
- **Sync dialogue:** `ae pull` states that it copies team summaries in (read-only) before it calls the API. `ae push` preview leads with what leaves the machine. A host that does not resolve is reported as a bad remote, not as a sync-contract upgrade. `qosai.app` / `api.qosai.app` are called out as the portal, not the sync API. Session `push`, `pull`, `workflows`, `runs`, `gaps`, and `tonight` require a firm key before opening a socket; `push --dry-run` stays local.
- **Command directory:** `commands` prints one verb per line with a `free` / `firm` / `both` mark. In the session, `/` opens a picker above the prompt: type to filter, up and down to move, tab to complete, enter to run.

## [2.0.1] - 2026-11-08

### Fixed
- **`ae rerun` counts as a trial:** `cmd_rerun` / `ledger.rerun_record_report` now record one trial in the run's family and project via `record_trials` (`n_added=1`, same config/data hashes as the original run, `source="rerun"`). Covered by `tests/test_trial_rule_and_manifest.py` (cumulative +1 after one rerun; +2 after two).
- **Short with no borrow withholds verdict:** When a run had short positions and `borrow_bps <= 0` (`sealable=False`), statistical verdicts are withheld. Output is `verdict="unverified"` with `verdict_reason="borrow not supplied for short positions"` in the CLI, MCP `score_backtest`, and committee memo. Seal still refuses. Covered by `tests/test_coded_signal.py::test_short_with_zero_borrow_withholds_verdict_and_refuses_seal`.
- **Auth product-boundary docstring:** `src/alphaengine/auth.py` now matches 2.0 policy — all local commands are free with no key; the firm `ae_live_` key is checked server-side only for push/pull/sync, shared ledger, remote run (`--url`), hosted MCP, import, AI, and network-gated commands (`workflows`, `runs`, `gaps`, `tonight`). README / CHANGELOG / `docs/free-vs-firm.md` aligned.
- **Boundary-guard clear-text logging (CodeQL):** `scripts/check_public_boundary.py` builds violation messages from path/line/constant labels only (never scanned source lines or subprocess stderr), so stderr logging cannot carry credential-shaped file content.

## [2.0.0] - 2026-11-08

### Added
- **Canonical Architecture & Boundary (`ARCHITECTURE.md` — QOS-151):** Formalized the boundary between the pure offline Python research engine (`alphaengine`) and the optional `quantOS` cloud platform (`/api/workspace/sync` and `/api/workspace/pull`). `import alphaengine` makes zero network requests and requires no account.
- **Unified Verdict Vocabulary (`Verdict` enum — QOS-156):** Standardized statistical verdict classifications across all validation, backtesting, walk-forward, and scoring pipelines to `Verdict.ROBUST` ("robust"), `Verdict.MARGINAL` ("marginal"), `Verdict.LIKELY_NOISE` ("likely_noise"), and `Verdict.UNVERIFIED` ("unverified"). Standardized deprecated 1.x aliases (`edge -> robust`, `inconclusive -> marginal`, `acceptable -> marginal`, `overfit -> likely_noise`, `not_recorded -> unverified`).
- **Reproducibility Run Manifest (`RunManifest` v1 — QOS-158):** Every run records a canonical JSON `manifest.json` referencing code SHA-256, dataset hashes, parameter hashes, observation horizons, annualization, cash rate, and transaction costs model specifications, with CAS object storage in `.alphaengine/objects/`.
- **Coded Target-Weights Adapter (`alphaengine.coded` — QOS-154, QOS-121, QOS-123):** Run user-coded Python signals exposing `signal(data_asof=..., params=...)` through engine-verified backtesting with AST static analysis, strict causal `data_asof` slicing (preventing look-ahead leaks), automatic weight validation and normalization, mandatory transaction costs (slippage, commissions, borrow rate, and final liquidation), and 400-combination grid safety caps.
- **Sync Contract v2 (`src/alphaengine/sync/` — QOS-152, QOS-161–QOS-167):** Formal `sync_contract = 2` schema with JSON Schema export, cursor-based pagination (`[sync_cursors]` in `project.toml`), per-attempt `trial_events` synchronization with UUID `attempt_id` idempotency, canonical `idea_id` and `kill_rule` models, optional metrics schema honesty, and per-item `accepted`/`duplicate`/`rejected` acknowledgements.
- **Keyring-First Auth & Local Diagnostics (QOS-155, QOS-168, QOS-169):** Keyring storage is prioritized with zero plaintext fallback when keyring is available. Added keyless `ae whoami`, `ae version` (with `--json`), and `ae doctor` commands.
- **14-Case Wheel Golden Test Suite (`tests/golden/` — QOS-157):** Deterministic end-to-end golden coverage running against the built `.whl` in an isolated site directory outside the repository tree, covering next-open fills, missing open fallbacks, same-close fills, final liquidation drag, short borrow accruals, dated ADV participation caps, volatility floors, misaligned market datasets, failed grid sweep combinations, repeated identical project sweeps, cash-rate consistency, walk-forward purge gaps, single-trial marginal caps, pinned synthetic DSR/PSR/PBO matrices, and coded signal execution.
- **Free/Firm Line & Boundary Security Guard (QOS-180, QOS-182):** Local workflow commands run 100% free and offline without credentials; CI boundary scanner (scripts/check_public_boundary.py) blocks server-only modules, secrets, or paid client gates.
- **Effective Trials & Notebook Run Interceptor (QOS-181):** Eigenvalue participation ratio {\\text{eff}} = (\\sum \\lambda_i)^2 / \\sum \\lambda_i^2$ integrated into multiple-testing adjustments; native src/alphaengine/notebook.py hook intercepting ad-hoc backtests and enforcing ledger attempt floors against silent =1$ assertions.
- **Audited 25-Tool MCP Registry & Gateway Specification (QOS-172, QOS-174, QOS-147):** Single source of truth in src/alphaengine/mcp/registry.py with 22 deterministic in-memory tools and 3 workspace/firm account tools, certified against lphaengine==2.0.0, documented via scripts/gen_gateway_doc.py in ALPHAENGINE_GATEWAY.md and mcp-server/README.md.
- **Pinned Distribution Digests & Shadow Copy Elimination (QOS-173, QOS-175, QOS-159):** Wheel lphaengine-2.0.0-py3-none-any.whl (sha256:91a4f699dc5d2a95cc603f8f1f6bfb343e3280e66e0ffddcc13e048b83222aca) and sdist (sha256:5424564fb8e8bd8f4170ab89527ee217a8ebefecd9733689642440a639496b81) pinned in constraints/engine.txt; AST scanner scripts/check_no_engine_copies.py enforcing zero shadow engine re-implementations outside lphaengine.core.

### Changed
- **William's Trial Counting Rule (QOS-153):** Every executed trial attempt now counts toward project cumulative trials (`N`). Identical re-runs record lineage via `duplicate_of` while continuing to increment cumulative trials (`9 -> 18`), eliminating silent trial count deflation.
- **Stated Output Conventions (QOS-156):** All validation and scoring outputs explicitly embed `annualization`, `risk_free`, and `costs_model` convention dictionaries.

### 2.0.0: output changes
- PBO CSCV golden verdict updated from `overfit` to `likely_noise` per canonical 2.0 `Verdict` enum.
- Single-trial unrecorded trial counts cap verdicts at `marginal` (previously `inconclusive`).
- Failed grid combinations in sweeps are preserved in `n_trials` denominator rather than discarded.

## [1.1.11] - 2026-11-04

### Fixed
- **Zero-volatility Sharpe tolerance (`core/performance.py`, `core/validation.py` — WIL-22 0.3):** Sample volatility below `1e-6` is treated as zero for Sharpe in `performance_report`, `_per_period_sharpe`, and the CSCV block Sharpe. Exactly `1e-6` still divides. A constant series whose float64 sample std is a positive residual no longer divides into a meaningless ratio. Series with volatility at or above `1e-6` are unchanged. Pinned goldens do not move.
- **Transaction cost on the final close (`core/backtest.py` — WIL-22 0.4):** A position still open on the last bar is closed at that bar's close and charged the same slippage, commission, and impact as any other fill. The last equity mark and `costs_per_bar` include that cost. A zero-cost close still leaves the mark unchanged.
- **One-trial verdict (`core/backtest.py` — WIL-23 0.9):** A missing trial count or a count of 1 stays `inconclusive` when the figure is not already `likely_noise`, and that validation result carries `deflation_applied: false`. A recorded count above 1 is unchanged and does not gain the flag.

## [1.1.10] - 2026-10-27

### Fixed
- **Explicit `kind="prices"|"returns"` and ambiguity refusal (`core/process.py` — M5):** Added `kind="prices"|"returns"` to `gbm_calibrate`, `jump_calibrate`, `garch_calibrate`, and `dgp_stress` via `_extract_returns`, refusing ambiguous all-positive series near `1.0` when `kind` is omitted. On a losing equity curve normalized at `1.0` (`median ~ 0.692`) with `kind="prices"`, daily log drift `mu` moves `0.692 -> -0.0012`.
- **Exact AR(1) OU stress simulation and non-stationary refusal (`core/process.py` — M6):** `_simulate_returns("ou", ...)` and `dgp_stress(..., dgp="ou")` now refuse non-mean-reverting calibrations instead of falling back to `kappa=0.1, theta=0, sigma=0.01`, simulate OU paths using the exact AR(1) transition $X_t = \theta(1-\phi) + \phi X_{t-1} + \sigma\sqrt{(1-\phi^2)/(2\kappa)}Z_t$, and convert positive levels to simple returns via $X_t / X_{t-1} - 1$ so simulated prices remain strictly positive on $\theta \approx 100$ fixtures.
- **Calibrated drift $\mu$ in GARCH stress and exact log-normal GBM returns (`core/process.py` — M7):** Recorded `mu` in `garch_calibrate`, added `mu` to simulated GARCH innovations in `_simulate_returns("garch", ...)` (moving `sharpe_q50` on a `Sharpe=1.60` GARCH fixture from `~0.02 -> ~1.58`), and updated GBM simulation to use $r_t = \exp(\mu + \sigma \varepsilon_t) - 1$.

## [1.1.9] - 2026-10-27

### Fixed
- **Ledger trial sources (`ledger.py`, `pipeline.py` — M8):** `n_trials_source="monte_carlo"` now adds `0` to cumulative trial counts (`18 + 80 -> 18` on `ae process ou`), and `n_trials_source="derived_from_universe"` (universe screening) counts `n_evaluated` only toward the screened `idea_id`/`family` (`family_trials`), not `project_trials`.
- **Risk-free rate and frequency forwarding in `record_run` (`ledger.py` — M9):** `record_run` now forwards `risk_free_rate` and `periods_per_year` into the cumulative `deflated_sharpe` calculation so non-daily or zero-cash-rate runs match `deflated_sharpe(..., risk_free_rate=rf, periods_per_year=ppy)`.
- **Harvey-Liu (2015) multiple-testing Sharpe haircut (`core/validation.py`, `core/backtest.py` — M13):** Added `harvey_liu_haircut` computing Bonferroni, Holm, and BHY adjusted p-values and haircutted annualized Sharpe ratios at both `n_trials` and `n_eff_participation` alongside `passes_harvey_liu` (`t > 3.0`) in `score_backtest`.
- **Per-period vs. annualized ICIR (`core/signals.py` — M3):** Changed `signal_icir`'s `icir` from `mean / sd * sqrt(n_periods)` (which duplicated `ic_t_stat`) to per-period `mean / sd` (on `[0.02, 0.04, 0.00, 0.06]`: `2.323790 -> 1.161895`), added `icir_annualized = icir * sqrt(periods_per_year / horizon)`, and kept `ic_t_stat = 2.323790`.
- **Per-period vs. annualized Grinold breadth IR (`core/active.py` — M4):** Added `periods_per_year` and `horizon` to `breadth_ir`, reporting both `implied_ir_per_period = TC * IC * sqrt(N_eff)` (`0.5` at `IC=0.05, N_eff=100`) and `implied_ir_annual = TC * IC * sqrt(N_eff * ppy / horizon)` (`1.732051` at monthly horizon).

## [1.1.8] - 2026-10-27

### Fixed
- **Causal EWMA volatility targeting (`core/allocate.py` — H4):** Fixed same-day look-ahead in `vol_target(..., method="ewma")` by computing day-$i$ leverage `lev_i` from prior variance `var_{i-1}` before updating `var` with `r_i^2`, excluding the `n_warmup` warmup observations from `scaled`, `realized_vol`, `mean_leverage`, and `max_leverage`, and reporting `n_warmup`. On the 5-point hand-worked fixture (`\lambda=0.5, warm=2, r=[0.01, -0.02, 0.03, -0.01, 0.02]`), post-warmup leverages move from `[0.262703, 0.342896, 0.327969]` (with look-ahead) to `[0.398410, 0.262703, 0.342896]`; on the seeded GARCH-$t(6)$ fixture (`target=0.10`), `realized_vol` moves `0.0953 -> 0.104356`.

## [1.1.7] - 2026-10-27

### Fixed
- **Engle-Granger MacKinnon cointegration p-values (`core/pairs.py` — H3):** Updated `engle_granger_test(log_a, log_b)` and `compute_spread_signal` (`analyze_pair`) to use `statsmodels.tsa.stattools.coint(log_a, log_b, trend="c")` (`pvalue_method="mackinnon_coint"`) while keeping the TLS hedge ratio for spread construction and sizing. Previously running univariate `adfuller` on the estimated-hedge residual inflated the false-positive rate on 400 independent random-walk pairs (`n=500`) from the nominal `5%` to `~22%` (`0.22 -> 0.0475`).

## [1.1.6] - 2026-10-27

### Fixed
- **GARCH(1,1) percent-return scaling and convergence honesty (`core/process.py`, `core/allocate.py` — H2):**
  - Fit `garch_calibrate` on percent returns (`r * 100`, `tol=1e-8`) and rescale $\omega$ and `var_path` by $10^{-4}$ back to decimal units. Previously fitting on decimal returns (`var0 ~ 1e-4, tol=1e-12`) caused SLSQP to stall at the initial guess `x0 = (0.05*var0, 0.05, 0.90)` on 4 of 6 seeded GARCH(1,1) paths (`n=3000, \alpha=0.08, \beta=0.90`); all 6 now converge with $\alpha \in [0.0622, 0.0878]$ and $\beta \in [0.8869, 0.9161]$ (on `seed=1`: `(0.05, 0.90) -> (0.087844, 0.891434)`, matching `arch` `(0.086216, 0.893527)` within $\pm 0.003$).
  - Report `converged=False` (and `None` parameters rather than silently returning `x0`) when SLSQP fails, when fitted parameters stay within `1e-6` of `x0`, or when the projected gradient norm is large, and propagate `converged` to `vol_target(method="garch")` and `dgp_stress(dgp="garch")`.
  - Added `arch>=7.0` to the `dev` optional extra for reference parity tests (`runtime` dependencies remain `numpy` and `scipy` only).

## [1.1.5] - 2026-10-27

### Fixed
- **Correlated-trial DSR and failed-trial counting (`core/validation.py`, `sweep/runner.py`, `ledger.py` — H5):**
  - Removed the `max(trials_sharpe_std, sr_est_sd)` floor in `deflated_sharpe` so supplied cross-trial Sharpe dispersion $\sigma_{\text{SR}} > 0$ is used directly without being overridden by single-series Lo (2002) sampling error when trials are positively correlated. On `N=100, T=1260, \rho=0.8` equicorrelated noise trials, annualized `sr0_expected_max` moves `~1.13 -> ~0.51`; on `N=50, T=1000, \rho=0.95`, per-period `sr0_expected_max` moves `0.072 -> ~0.017`. On the `alphaengine.demo` 9-trial MA grid, `sr0_expected_max` moves `0.0736 -> 0.0493` and `deflated_sharpe` moves `0.4004 -> 0.5625`. Pinned single-series `DSR_GOLDEN` values in `tests/test_goldens.py` are unchanged.
  - Added `n_eff_participation(matrix_or_corr)` computing $(\sum \lambda_i)^2 / \sum \lambda_i^2$ over the eigenvalues of the trial-return correlation matrix, and reported `n_eff_participation` and diagnostic `deflated_sharpe_at_n_eff` in `SweepResult.verdict()` and ledger run figures.
  - Excluded failed grid trials from the effective trial count `N` (`len(ok)`) and fixed `best` column indexing when earlier grid trials fail.

## [1.1.4] - 2026-10-27

### Fixed
- **Cornish-Fisher VaR skewness sign (`core/risk.py` — H1):** Added `cornish_fisher_loss_z(confidence, skew, excess_kurt)` using the negated left-tail expansion $z - (z^2 - 1)S/6 + (z^3 - 3z)K/24 - (2z^3 - 5z)S^2/36$ at $z = \Phi^{-1}(\text{confidence}) > 0$. Previously the $(z^2 - 1)S/6$ term had a positive sign, causing negative skewness to reduce VaR instead of increasing it. At `confidence=0.95`, `S=-1, K=0` moves `1.341814 -> 1.910328` (`S=+1, K=0` moves `1.910328 -> 1.341814`); on the `rets(13, 400)` golden fixture (`skewness=+0.088`), `cornish_fisher.z_adjusted` moves `1.653 -> 1.629` and `cornish_fisher.var_pct` moves `1.85 -> 1.82` while all pinned golden values (`parametric.var_pct = 1.84`) remain unchanged.

## [1.1.3] - 2026-10-26

### Fixed
- **CodeQL URL assertion check (`tests/test_project.py`, `tests/test_cli.py`):** Replaced substring URL checks (`"https://..." in out`) with exact token equality (`out.split()[-1] == "https://..."`) to resolve the CodeQL `py/incomplete-url-substring-sanitization` alert.

### Changed
- **Two-branch workflow (`development` -> `main`):** Configured CI (`ci.yml`) and CodeQL (`codeql.yml`) across `development` and `main`.

## [1.1.2] - 2026-10-24

### Fixed
- **Array-like inputs across validation and metrics (`core/validation.py`, `core/performance.py`, `core/risk.py`):** Replaced truthiness checks (`returns or []`, `if equity_curve:`, `if benchmark_returns:`, `portfolio_returns or []`) with `np.asarray` conversion so `deflated_sharpe`, `min_track_record_length`, `combinatorial_oos_stability` / `cpcv_score`, `pbo_cscv`, `performance_report`, and `compute_var_cvar` accept Python `list`, NumPy `ndarray`, and pandas `Series` / `DataFrame` without raising `ValueError: The truth value of an array/Series is ambiguous`.
- **Complete `_GATED_COMMANDS` and unified 401/403 refusal (`cli.py`):** Added `workflows`, `runs`, `gaps`, and `tonight` to `_GATED_COMMANDS` so every gated command goes through `require_firm_key()`, and replaced the separate `"Not authenticated"` refusal block with `FIRM_KEY_ERROR_MESSAGE`.
- **Live-monitor trial accounting (`watch.py`):** `ae monitor <run> --live <file>` (`monitor_live`) now records `n_trials=0` (`already_counted_in_ledger=True`) so out-of-sample live drift checks never inflate the project's cumulative trial count `N`.
- **Clean SLSQP bounds clipping (`core/process.py`, `core/allocate.py`):** Suppressed the benign SciPy SLSQP bounds-clipping `RuntimeWarning` during GARCH(1,1) and risk-parity optimization.

### Changed
- **Security policy (`SECURITY.md`):** Replaced personal email contact with [GitHub Private Vulnerability Reporting / Security Advisories](https://github.com/quantOSC/alphaengine/security/advisories/new).

## [1.1.1] - 2026-10-24

### Added
- **Single firm-key choke point (`alphaengine.auth.require_firm_key`):** Used by every gated command (`run`, `show`, `monitor`/`watch`, `validate`, `screen`, `diagnose`, `signal`, `stress`, `overlap`, `size`, `workflows`, `runs`, `gaps`, `tonight`, and the CLI OS: `init`, `log`, `diff`, `rerun`, `data`, `idea`, `seal`, `report`, `remote`, `push`, `pull`, `plugin`, `shell`). Free and keyless forever: `import alphaengine`, `alphaengine demo`, `alphaengine process`, and `ae verify`.
- **OS keychain support & key redaction:** `auth.py` stores keys in the OS keychain (`keyring`) when available with `~/.config/alphaengine/credentials.json` (`0600`) as fallback, and `redact_secrets()` strips `ae_live_*` tokens from CLI output, error messages, tracebacks, and `--json` envelopes.
- **Canonical SHA-256 contract & golden fixture (`alphaengine/contracts/hash_golden.json`):** Unified `content_sha256`, study seals, `.alphaengine/objects/` CAS blobs, dataset hashes, and parameter hashes on `canonical_sha256()` (Schema 1.2 sorted-key JSON, `.8f` float formatting, 64-hex SHA-256). Added `verify_study_mode()` so studies sealed under the pre-1.2 legacy format still verify and are labeled `"legacy"`.
- **Free vs. Firm documentation (`docs/free-vs-firm.md`):** Documents the offline open-source library boundary, firm `ae_live_` Connect keys, and what uses the network.
- **Socket-blocked offline smoke test:** Replaced the import-only check in `tests/test_smoke.py` with a socket-blocked test (`socket.socket` and `socket.create_connection` patched to raise) that imports `alphaengine` and executes `deflated_sharpe` (DSR), `pbo_cscv` (PBO via CSCV), `combinatorial_oos_stability`, `performance_report`, `compute_var_cvar`, `sweep`, `load_csv`, `from_quantconnect`, and `from_vectorbt`.

### Changed
- **Cumulative project-wide trials & DSR everywhere:** Project-wide cumulative trial counts (`project_trials` across `.alphaengine/ledger/trials.jsonl`) now feed every DSR — run output, headline `deflated_sharpe` and `n_trials`, `ae push` payloads, and `ae seal` studies — with no per-run or per-family reset.
- **Identical re-run deduplication:** Re-running an identical configuration (`command`, `params_hash`, and `dataset_hashes` matching a prior run in `.alphaengine/ledger/runs.jsonl`) records `duplicate_of` and adds `0` new trials (`9 -> 9`), whereas distinct configurations always increment cumulative `N` (`9 -> 18`).
- **Removed bare `except Exception: pass` in `sweep/runner.py`:** `_maybe_record_project_sweep` now raises a descriptive `RuntimeError` when a discovered `.alphaengine/` project ledger cannot be written.
- **Metadata-driven `__version__` and naming cleanup:** `__version__` is loaded via `importlib.metadata.version("alphaengine")` with no hardcoded version strings; standardized `combinatorial_oos_stability` (with `cpcv_score` emitting `DeprecationWarning`) and `PBO via CSCV` across docs and top-level exports.

### Removed
- **Retail CLI path (`--retail` and `/api/retail/ledger/import`):** Removed `--retail` from `report` and CLI dispatch. Retail ledger import is performed via web upload in the quantOS portal.

## [1.1.0] - 2026-10-24

### Added
- **Project workspace (`ae init` and `ae` alias):** Initializes `.alphaengine/` (`project.toml`, `ledger/`, `data/`, `studies/`, `ideas/`, `universes/`, and SHA-256 content-addressed `objects/`). Commands walk up from the current directory to locate the project; documented in `docs/project-format.md`.
- **Project-wide ledger (`ae log`, `ae show`, `ae diff`, `ae rerun`):** Every run and `sweep()` inside a project writes an append-only run record and accumulates trial counts across runs on the same `idea_id` or `family`.
- **Dataset registry (`ae data add`, `ae data list`, `ae data show`, `ae data lineage`):** Registers CSV and Parquet datasets locally with full 64-hex SHA-256 hashes, row counts, date ranges, column schemas, and checks for duplicate timestamps, gaps, look-ahead rows (`--asof-col`), and survivorship hints.
- **Standard result envelope (`v1.0`), pipes, and declarative YAML pipelines:** Added `--json` and `--stdin` support across commands (`ae screen --json | ae validate --stdin | ae size --stdin`), `ae run <pipeline.yaml>`, two example pipelines in `examples/`, and `docs/result-format.md`.
- **Hypotheses as objects (`ae idea new`, `ae idea list`, `ae idea status`, `ae idea show`):** First-class hypothesis tracking with `--kill-if` rule evaluation, `--idea <id>` run linking, and pre-run prior-work checks.
- **Extended seal, verify, and committee memos:** `ae seal <run|idea>`, `ae verify <study.json> [--data <file>]`, and `ae report memo <idea|run> --format md|pdf` where every figure cites its `[run_id]`.
- **Research shell (`ae shell`):** Interactive shell with tab completion over verbs, run IDs, dataset names, and idea IDs, a project status line with cumulative trial count, inline ledger/idea commands, and automatic ledger recording of agent proposals.
- **Entry-point plugin system (`alphaengine.plugins`, `ae plugin list`):** Supports `loader`, `method`, and `template` plugins, with `quantconnect`, `vectorbt`, `csv`, `deflated_sharpe`, `combinatorial_oos_stability`, and `committee_memo` registered as built-ins (`docs/plugins.md`).
- **Local file watcher & live drift monitor:** `ae watch <pipeline.yaml>` re-runs pipelines when watched datasets change on disk; `ae monitor <run> --live <file>` compares live returns against the backtest's bootstrapped 95% intervals.
- **Opt-in workspace sync (`ae remote`, `ae push [--dry-run]`, `ae pull`):** Syncs sealed studies, allowlisted ledger runs, and ideas to `POST /api/workspace/sync` (with 404 fallback to `POST /api/me/runs/ingest`), enforcing the 512-element series cap and never uploading dataset rows.

## [1.0.3] - 2026-10-24

### Added
- **Sealed studies (Schema 1.2):** Canonical-JSON SHA-256 content hash (`content_sha256` with sorted keys and fixed 8-decimal float formatting), full 64-hex `data_hash`, and optional per-trial ledger export (`SweepResult.ledger()`, `include_ledger=True`).
- **CLI study verbs:** `alphaengine seal <study.json>` (writes `content_sha256` and verifies on re-run) and `alphaengine report <study.json> [--retail]` (reports to `/api/me/runs/ingest` by default or `/api/retail/ledger/import` with `--retail`).
- **Complete study ingest payload:** `study/report.py` `_payload()` now includes `selection` (PBO), `psr_vs_zero`, `sr0_expected_max`, `min_track_record_length`, `grid_keys`, `n_failed_trials`, `content_sha256`, and optional `assignment_id` and `thesis_id`.
- **Interop loaders (`alphaengine.io`):** `from_quantconnect(path)` and `from_vectorbt(portfolio_or_csv)` construct a `Study` with returns, performance metrics, data hash, and trial-count provenance (`"asserted"` when provided/present, `"not_recorded"` with verdict refusal when absent).
- **Credentials purge:** `alphaengine logout --purge` removes `~/.config/alphaengine/credentials.json`, cleans up its config directory, and clears managed keys from the current process.
- **API URL override:** `ALPHAENGINE_API_URL` environment variable and unified `DEFAULT_API_URL` constant across CLI and study reporting.
- **Security & governance:** Weekly Dependabot configuration (pip + GitHub Actions), Python CodeQL workflow, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and GitHub issue templates.

### Changed
- **Opt-in series sharing on `/traces`:** `_report_trace` sends scalar figures only by default. Uploading full series to `/api/harness/runs/{id}/traces` requires `--share-series` or `ALPHAENGINE_SHARE_SERIES=1`; any payload sent without opt-in is guarded at most 512 elements.
- **Deliberate math & golden updates:**
  - `deflated_sharpe(..., n_trials=1)` no longer silently deflates as `N=2`. At `n_trials=1`, `sr0_expected_max` is `0.0` (was `0.037` on the `rets(9, 200)` golden) and `deflated_sharpe` equals `psr_vs_zero` (`0.8434`, was `0.6875` on the golden), with an explicit note that no multiple-testing deflation applies.
  - `SweepResult.verdict()` passes the cross-trial Sharpe dispersion across valid grid trials into `deflated_sharpe` per Bailey & López de Prado (2014), falling back to single-series sampling error only when fewer than 2 valid trials exist.
  - Renamed `cpcv_score` to `combinatorial_oos_stability` (keeping `cpcv_score` as a deprecated alias) to accurately describe single-stream purged/embargoed sub-sample stability.
  - `pbo_cscv` validates `n_splits` (even integer $\ge 2$) and raises a clear `ValueError`.
- **Neutral framing:** Added *"Research tool, not investment advice"* disclaimer to README, `--help`, and the boot screen; renamed user-facing bakeoff `survivor` / `survivor_weights` to `top_ranked_config` / `model_weights` while preserving backward-compatible dictionary keys.
- **Release guard:** `.github/workflows/publish.yml` verifies that the git tag matches `v{__version__}` before building.

## [1.0.2] - 2026-10-20

### Added
- **Four-pass adversarial GAN bakeoff:** `run_bakeoff` and `core.bakeoff.referee` run four passes (eight candidate proposals across `equal`, `hrp`, `risk_parity`, `inverse_vol`, `var_sorted`, `low_vol`, `momentum`, and `reversion` against eight regime, tail, rate, and crash-cluster attacks) under a hard 12-call, 60-second ceiling.
- **Multi-pass bakeoff scorecard in PDF reports:** Cumulative wealth across passes, in-sample vs. post-attack Sharpe comparison, and candidate scorecard table.

## [1.0.1] - 2026-10-19

### Added
- **Harness simulation tools:** Added `monte_carlo` and `scenarios` to the local session tool stack.
- **Multi-page PDF & text reports:** Accepted session traces render multi-panel portfolio, scenario stress, Monte Carlo fan, and bakeoff reports to the user's `Downloads` folder.

### Fixed
- **Ledoit-Wolf sample-count divisor:** Fixed sample covariance scaling in `ledoit_wolf_cov` so `hrp_weights` and `risk_parity_weights` differentiate weights across wide panels.

## [1.0.0] - 2026-10-18

### Added
- **Interactive terminal simulator (`alphaengine`):** Full-screen Textual session where plain-English questions execute as a deterministic stack of local tool calls (`profile`, `align`, `regime`, `price`, `reprice`, `correlation`, `covariance`, `cointegration`, `portfolio`, `overlap`, `performance`, `var`, `process`, `workflow`, `bakeoff`) with citation guarding.
- **Pinned cash rate & statistical refinements:** Default risk-free rate pinned to the H.15 3-month Treasury constant maturity (`4.21%` as of `2026-10-06`, `DGS3MO`; pass `0` for excess of zero), automatic Newey-West HAC lag selection in factor regressions, and Benjamini-Hochberg FDR survivors in cointegration screening.
