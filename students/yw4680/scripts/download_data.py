"""Download the two public datasets into data/.

* Forest Cover Type (UCI ML Repository, ~11 MB)
* RouterBench, 0-shot split (Hu et al., 2024; Hugging Face, ~100 MB)

    python scripts/download_data.py
"""
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = {
    "covertype.zip": "https://archive.ics.uci.edu/static/public/31/covertype.zip",
    "routerbench_0shot.pkl":
        "https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl",
}

if __name__ == "__main__":
    data = os.path.join(ROOT, "data")
    os.makedirs(data, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(data, name)
        if os.path.exists(path):
            print("exists:", path)
            continue
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
        print("saved", path, os.path.getsize(path), "bytes")
