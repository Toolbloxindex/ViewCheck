"""Verify every frozen file in this directory before replay."""
from pathlib import Path
import hashlib

root = Path(__file__).parent
records = (root/"SHA256SUMS").read_text(encoding="ascii").splitlines()
for line in records:
    digest,name = line.split("  ",1)
    if Path(name).name != name or len(digest) != 64:
        raise ValueError("Invalid local receipt")
    if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
        raise ValueError("Digest mismatch in "+name)
print("PASS",len(records),"files")
