"""Limited Helsinki 2022 public data acquisition. No downloaded code is executed."""

from pathlib import Path
import json, sys, hashlib, time, zipfile
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
FILES = {
    "train": (
        "htc2022_teaching_data.zip",
        13919059,
        "185a0ad518e4c6cd9c4153f6060ef327",
    ),
    "held": ("htc2022_test_data.zip", 109762897, "d3ec3cac33ee3872329a466b19ae8146"),
}


def path(group):
    return CACHE / FILES[group][0]


def obtain(group):
    name, size, md5 = FILES[group]
    target = path(group)
    url = f"https://zenodo.org/api/records/8041800/files/{name}/content"
    CACHE.mkdir(exist_ok=True)
    t = time.perf_counter()
    if not target.is_file():
        tmp = target.with_suffix(".partial")
        n = 0
        with requests.get(url, timeout=(10, 60), stream=True) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for x in resp.iter_content(2**19):
                    n += len(x)
                    if n > size:
                        raise ValueError("unexpected archive size")
                    f.write(x)
        if (
            tmp.stat().st_size != size
            or hashlib.md5(tmp.read_bytes()).hexdigest() != md5
        ):
            raise ValueError("digest mismatch")
        tmp.rename(target)
    raw = target.read_bytes()
    if len(raw) != size or hashlib.md5(raw).hexdigest() != md5:
        raise ValueError("unexpected source")
    receipt = dict(url=url, size=size, md5=md5, sha256=hashlib.sha256(raw).hexdigest())
    print(receipt, "seconds", round(time.perf_counter() - t, 3))
    return target


if __name__ == "__main__":
    for key in sys.argv[1:]:
        f = obtain(key)
        with zipfile.ZipFile(f) as z:
            print("count", len(z.infolist()))
            if key == "train":
                for i in z.infolist():
                    print(i.filename, i.file_size)
