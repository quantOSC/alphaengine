#!/usr/bin/env python3
"""Generator and drift guard for ALPHAENGINE_GATEWAY.md (QOS-174).

Generates `ALPHAENGINE_GATEWAY.md` directly from the code-side tool registry
`src/alphaengine/mcp/registry.py` to ensure complete accuracy, resolving links,
documenting all 25 tools, state models, auth, and version conventions.

Run:
    python scripts/gen_gateway_doc.py --check   # Fails if document is out of sync
    python scripts/gen_gateway_doc.py --write   # Overwrites document with latest schema
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATEWAY_DOC = ROOT / "docs" / "ALPHAENGINE_GATEWAY.md"

# Add src to sys.path so we can import alphaengine.mcp
sys.path.insert(0, str(ROOT / "src"))

from alphaengine._version import current_engine_version  # noqa: E402
from alphaengine.mcp.registry import _MCP_TOOLS  # noqa: E402


def build_gateway_markdown() -> str:
    """Construct full ALPHAENGINE_GATEWAY.md content from the audited tool registry."""
    engine_ver = current_engine_version()

    tool_rows = []
    for t in _MCP_TOOLS:
        tool_rows.append(
            f"| `{t.name}` | {t.kind.capitalize()} | `{t.inputs_summary}` | `{t.outputs_summary}` | {t.storage} | {t.description} |"
        )

    tools_table = "\n".join(tool_rows)

    return f"""# AlphaEngine Gateway (`alphaengine` MCP Server)

This document provides the authoritative architectural specification and reference for the **AlphaEngine Model Context Protocol (MCP) Gateway** (`QOS-147`, `QOS-172`, `QOS-174`).

---

## 1. Gateway Architecture & Identity

- **Server Name:** `alphaengine`
- **Engine Version:** `{engine_ver}`
- **Local:** Install `pip install "alphaengine[mcp]"` and run `alphaengine-mcp` over stdio.
  The 22 read-only tools need no account. Inputs stay in the local process unless your client shares them.
- **Firm:** Connect a remote client to `https://aemcp.up.railway.app/mcp` via OAuth or an org key.
  The hosted catalog is separate. Discover its tools with `tools/list`. Firm usage follows the workspace contract.
- **Solo:** Web-only research with a curated tool selection. No hosted MCP credential.

## 2. Python registry

Only deterministic entries are exported by the local server. The last three helpers affect local project files.
They do not submit hosted jobs or authorize workspace access.

| Tool Name | Type | Inputs | Outputs | State & Storage | Description |
|:---|:---:|:---|:---|:---|:---|
{tools_table}

---

## 3. Computation receipts

Local results contain `result` and `record`. Use `alphaengine.mcp.catalog.verify(envelope, arguments)`
to rerun the computation and compare its version, inputs and output. Hashes provide integrity checks,
not proof of who performed the calculation. Use the same engine version and numeric environment for exact replay.

## 4. Engine Conventions & Output Standards

Every tool output returning numeric or qualitative evaluation conforms to AlphaEngine 3.0 standards:

1. **Live Engine Version Stamp:** Every figure and response object includes `"engine_version": "{engine_ver}"`.
2. **Unified Verdict Vocabulary:** Overfitting and validation tools emit the canonical 2.0 `Verdict` enum:
   - `robust` (DSR \(\\ge 0.90\), PBO \(\\le 0.20\), \(N > 1\))
   - `marginal` (\(0.50 \\le \\text{{DSR}} < 0.90\) or unassisted \(N \\le 1\))
   - `likely_noise` (DSR \(< 0.50\) or PBO \(> 0.50\))
   - `unverified` (data insufficient for statistical evaluation)
3. **Cash-Rate Policy:** Excess returns subtract the pinned 4.21% annualized rate (DGS3MO bill) unless `risk_free_rate=0.0` is explicitly requested.
4. **Trial Accounting:** Effective independent trials (\(N_{{\\text{{eff}}}}\)) via the eigenvalue participation ratio \((\\sum \\lambda_i)^2 / \\sum \\lambda_i^2\) are reported alongside raw \(N\) on correlated grids.

---

## 5. Scope Boundaries: What MCP Does NOT Do

- **No Python Source Upload:** The MCP gateway does not accept arbitrary Python code uploads or execute unvetted user code on the host.
- **Coded Strategy Redirection:** Coded target-weight strategies (`signal(*, data_asof, params)`) are evaluated locally through the AlphaEngine CLI (`ae run --signal`) or inside isolated, hardened execution containers.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and check ALPHAENGINE_GATEWAY.md")
    parser.add_argument(
        "--check", action="store_true", help="Check whether ALPHAENGINE_GATEWAY.md is up to date"
    )
    parser.add_argument("--write", action="store_true", help="Write ALPHAENGINE_GATEWAY.md")
    args = parser.parse_args()

    content = build_gateway_markdown()

    if args.write or not args.check:
        GATEWAY_DOC.write_text(content, encoding="utf-8")
        print(f"ALPHAENGINE_GATEWAY.md written successfully ({len(_MCP_TOOLS)} tools).")
        return 0

    if not GATEWAY_DOC.is_file():
        print(f"ERROR: {GATEWAY_DOC} does not exist. Run with --write.", file=sys.stderr)
        return 1

    current = GATEWAY_DOC.read_text(encoding="utf-8")
    if current != content:
        print(
            "ERROR: ALPHAENGINE_GATEWAY.md is out of sync with src/alphaengine/mcp/registry.py.",
            file=sys.stderr,
        )
        print("Run `python scripts/gen_gateway_doc.py --write` to update.", file=sys.stderr)
        return 1

    print("ALPHAENGINE_GATEWAY.md is current and matches the 25-tool MCP registry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
