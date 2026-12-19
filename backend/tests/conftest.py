"""Run the tests against a throwaway database, never the app's real data/crowdpulse.db."""

import os
import tempfile
from pathlib import Path

if "CROWDPULSE_TEST_KEEP_DATABASE_URL" not in os.environ:
    _db = Path(tempfile.mkdtemp(prefix="crowdpulse-tests-")) / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_db.as_posix()}"
