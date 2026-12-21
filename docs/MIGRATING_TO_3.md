# Reproducing a study with AlphaEngine 3

Preserve the original record, dataset, dependencies, timestamps and engine for historical verification.
Install 3.0.0 separately and run a new study from the original inputs. A 3.0.0 run is new evidence.

- Mark open positions with information available at the execution time. A carried close can value an open position but cannot fill a liquidation. Next-open sizing and short borrow now use the appropriate prior mark. These explain the first and fourth changed wheel fixtures.
- Align every grid candidate to identical dates after the longest lookback. Nonfinite returns and ragged grids fail explicitly. The eleventh fixture uses a common five-bar warmup. Out-of-sample folds are disjoint.
- Validation uses the corrected Sharpe variance calculation. The fourteenth fixture changes the probability while retaining the same trial count, selected signal and verdict.
- Supply dated observations consistently. Mixing implicit and explicit calendars is ambiguous. Specify whether calibration inputs represent prices or returns.
- The previous reference values remain in `tests/golden/expected/wheel_goldens_v2.json`. Version 3 uses a separate file. Rounded fixture values are exact. Risk contributions are checked within two millionths.

## Connect an agent

Install `pip install "alphaengine[mcp]==3.0.0"`. The local stdio server only runs deterministic calculations.
The [MCP guide](../mcp-server/README.md) covers hosted Firm access. Firm CLI sync uses `https://qosai.app`.
Preview outgoing data before pushing. The CLI's local project and the web workspace have separate ownership.

```python
from alphaengine.mcp.catalog import compute, verify

inputs = {"cov_matrix": [[1, 0], [0, 1]]}
answer = compute("risk_parity", inputs)
assert verify(answer, inputs)
```
