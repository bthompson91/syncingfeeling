#!/usr/bin/env python3
"""Extract the <script> from app.PAGE and syntax-check it with node.

Skips gracefully (exit 0) when node is not installed, so it can run
anywhere. Run: python3 tests/test_page_js.py
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402


def main():
    m = re.search(r"<script>(.*)</script>", app.PAGE, re.S)
    assert m, "no <script> block found in app.PAGE"
    script = m.group(1)
    assert script.strip(), "PAGE script is empty"
    node = shutil.which("node")
    if not node:
        print("SKIP: node not found, PAGE script not syntax-checked")
        return 0
    with tempfile.NamedTemporaryFile(
            "w", suffix=".js", delete=False) as fh:
        fh.write(script)
        path = fh.name
    try:
        r = subprocess.run([node, "--check", path],
                           capture_output=True, text=True)
    finally:
        Path(path).unlink(missing_ok=True)
    if r.returncode != 0:
        print("FAIL: node --check rejected the PAGE script")
        print(r.stderr)
        return 1
    print(f"OK: PAGE script ({len(script)} bytes) passes node --check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
