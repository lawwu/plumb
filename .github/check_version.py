"""Fail if src/ changed since a branch and the version in pyproject.toml wasn't raised.

    python3 .github/check_version.py origin/main
"""

import subprocess
import sys
import tomllib


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def version(ref: str) -> tuple[int, ...]:
    text = tomllib.loads(git("show", f"{ref}:pyproject.toml"))["project"]["version"]
    return tuple(int(part) for part in text.split("."))


base = sys.argv[1]
if not git("diff", "--name-only", f"{base}...HEAD", "--", "src"):
    print("src/ hasn't changed, so the version can stay.")
elif version("HEAD") > version(base):
    print("The version was raised.")
else:
    sys.exit("src/ changed: raise the version in pyproject.toml and run uv lock.")
