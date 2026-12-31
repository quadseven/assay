"""The grug checkout the Elder eval tests measure, named by GRUG_CHECKOUT.

Two tests read files that belong to grug itself rather than to the suite: the
committed review ledger the corpus is built from, and the shipped attester
script. `conftest.py` checks that the variable names a grug checkout before
any test is collected.
"""

from __future__ import annotations

import os
from pathlib import Path

GRUG_ROOT = Path(os.environ["GRUG_CHECKOUT"]).resolve()
