"""Verify distribution hashes from code/ with the Python standard library."""
import hashlib
from pathlib import Path

records = Path("SHA256SUMS").read_text(encoding="utf8").splitlines()
for line in records:
    expected, name = line.split("  ", 1)
    with Path(name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
print(f"Verified {len(records)} files.")
