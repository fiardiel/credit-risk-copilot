"""The repo is public: tracked files must not leak this machine's folder paths (they contain the username)."""

import subprocess
from pathlib import Path


def test_no_local_paths_in_tracked_files():
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    leaks = [f for f in files if Path(f).suffix in {".py", ".md", ".ipynb", ".toml", ".txt"}
             and "/Users/" in Path(f).read_text(errors="ignore")
             and f != "tests/test_public_repo.py"]
    assert leaks == []
