
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from triage.embeddings import DEFAULT_DIR, FILES, REPO


def main() -> int:
    DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        dest = DEFAULT_DIR / name
        if dest.exists():
            print(f"{name}: already present")
            continue
        url = f"https://huggingface.co/{REPO}/resolve/main/{remote}"
        print(f"{name}: downloading {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    print("done:", DEFAULT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
