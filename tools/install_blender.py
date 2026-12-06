"""Download portable Blender (zip) into tools/blender. Used because winget download returned 403."""
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

TOOLS = Path("c:/projects/aovfilmfactory/tools")
TOOLS.mkdir(exist_ok=True)
SERIES = sys.argv[1] if len(sys.argv) > 1 else "Blender4.2"
BASE = f"https://mirror.clarkson.edu/blender/release/{SERIES}/"

req = urllib.request.Request(BASE, headers={"User-Agent": "Mozilla/5.0"})
html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
zips = sorted(set(re.findall(r'href="(blender-[\d.]+-windows-x64\.zip)"', html)))
print("Found:", zips)
name = zips[-1]
dest = TOOLS / name
if not dest.exists():
    print("Downloading", BASE + name)
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
print("Extracting...")
with zipfile.ZipFile(dest) as z:
    z.extractall(TOOLS)
exes = list(TOOLS.glob("blender-*/blender.exe"))
print("Blender exe:", exes)
