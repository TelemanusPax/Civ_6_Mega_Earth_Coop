"""Gets the paintings of tools/civs/SOURCES.json from Wikimedia Commons into build/art/src, those that are not there yet.

    python tools/civs/fetch_pictures.py

Every one is in the public domain or CC0. One at a time with a pause: Commons turns away clients that ask too fast.
"""
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "build", "art", "src")


def get(url):
    for _ in range(8):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "painting-fetcher/1.0"})
            return urllib.request.urlopen(request, timeout=60).read()
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(int(error.headers.get("retry-after") or 30) + 5)
        except urllib.error.URLError:
            time.sleep(3)
    raise SystemExit("No answer for " + url)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(HERE, "SOURCES.json"), encoding="utf-8") as f:
        sources = json.load(f)
    for name, source in sources.items():
        path = os.path.join(OUT, name + ".img")
        if not os.path.exists(path):
            data = get(source["download"])
            with open(path, "wb") as f:
                f.write(data)
            print(name, len(data))
            time.sleep(2.5)
    print(len(sources), "paintings in", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
