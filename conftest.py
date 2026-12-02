"""Global pytest safety guard.

Unit/integration tests must never inherit the production DATABASE_URL from the
developer's .env file. Modules call load_dotenv() during import, so seed a
non-PostgreSQL value before test collection begins. Tests that need a specific
database already monkeypatch their own SQLite path.
"""

import os
import tempfile


os.environ["DATABASE_URL"] = "sqlite-test-isolation"
# Ana kural tarama günlüğü (api/grw_scan_log) testlerde depo içindeki data/ klasörüne yazmasın.
os.environ["GRW_SCAN_LOG_PATH"] = os.path.join(tempfile.mkdtemp(prefix="grw_log_"), "grw_scan_log.json")
