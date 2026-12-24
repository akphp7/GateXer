"""Get the trained checkpoints and the held-out data slice the dashboard needs (about 210 MB, not kept in git).

    python dashboard/fetch_assets.py                      # download from the GitHub release
    python dashboard/fetch_assets.py path/to/bundle.zip   # or unpack a local copy

The archive is checked against a pinned SHA-256 before anything is unpacked: checkpoints are pickles, so only a known file is loaded.
"""
import hashlib
import os
import sys
import tempfile
import zipfile

import requests

URL = "https://github.com/akphp7/GateXer/releases/download/dashboard-v1/gx_dashboard_bundle.zip"
SHA256 = "14cfe5a48cc3d896ad4d5a99c531d71a0c9915f2e40948aa0c6b0f0529fc1d9c"
ASSETS = os.environ.get("GX_ASSETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"))


def ready(assets=ASSETS):
    """True when a bundle is present and no unpacking was cut short."""
    return (os.path.isdir(os.path.join(assets, "models")) and os.path.isdir(os.path.join(assets, "meta"))
            and not os.path.exists(os.path.join(assets, ".unpacking")))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def unpack(path, assets=ASSETS, sha256=SHA256):
    got = sha256_of(path)
    if got != sha256:
        raise ValueError(f"Checksum mismatch: expected {sha256[:12]}..., got {got[:12]}.... The archive was not unpacked.")
    root = os.path.realpath(assets)
    os.makedirs(root, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not os.path.realpath(os.path.join(root, name)).startswith(root + os.sep):
                raise ValueError(f"Unsafe path in archive: {name}")
        marker = os.path.join(root, ".unpacking")          # left behind if we are interrupted, so ready() stays False
        open(marker, "w").close()
        z.extractall(root)
        os.remove(marker)


def download(url=URL, assets=ASSETS, sha256=SHA256):
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    try:
        with os.fdopen(fd, "wb") as f, requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            for block in r.iter_content(1 << 20):
                f.write(block)
        unpack(tmp, assets, sha256)
    finally:
        os.remove(tmp)


def ensure(assets=ASSETS):
    if not ready(assets):
        download(assets=assets)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        unpack(sys.argv[1])
    else:
        ensure()
    print("Assets ready in", ASSETS)
