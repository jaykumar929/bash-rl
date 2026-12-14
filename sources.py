import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

CACHE = Path.home() / ".local/share/bash-rl/sources"
SOURCES = {
    "more-itertools-10.5.0": "5482bfef7849c25dc3c6dd53a6173ae4795da2a41a80faea6700d9f5846c5da6",
    "packaging-24.2": "c228a6dc5e932d346bc5739379109d49e8853dd8223571c7c5b55260edc0b97f",
}


def fetch(release):
    name, version = release.rsplit("-", 1)
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30) as response:
        metadata = json.load(response)
    url = next(f["url"] for f in metadata["urls"] if f["packagetype"] == "sdist")
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SOURCES[release]:
        raise ValueError("Unexpected archive digest")
    root = CACHE / release
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            relative = Path(member.name).relative_to(release)
            if ".." in relative.parts:
                raise ValueError(member.name)
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
    print(root)


if __name__ == "__main__":
    for release in SOURCES:
        fetch(release)
