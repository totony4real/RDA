"""Install this branch's pinned core from the same full Git clone."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-deps", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    commit = (root / "core-ref.txt").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid core commit")
    subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", commit + ":src/rda/__init__.py"],
        check=True,
    )
    with tempfile.TemporaryDirectory(prefix="rda-core-") as tmp:
        archive = Path(tmp) / "rda-core.tar.gz"
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "archive",
                "--format=tar.gz",
                "--prefix=rda-core/",
                "--output=" + str(archive),
                commit,
            ],
            check=True,
        )
        # PyTorch is installed explicitly by the user; never replace its CUDA build.
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-deps",
        ]
        subprocess.run(command + [str(archive)], check=True)
    print("Installed shared RDA core commit", commit)


if __name__ == "__main__":
    main()
