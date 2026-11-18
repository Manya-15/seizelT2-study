"""List every object of SeizeIT2 (OpenNeuro ds005873) in the public S3 bucket.

Writes manifest/manifest.csv with columns key,size. Listing only: no data files
are downloaded. Standard library only.
"""
import csv
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds005873/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def main(out_path: str) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    token = None
    n = 0
    total = 0
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "size"])
        while True:
            q = {"list-type": "2", "prefix": PREFIX, "max-keys": "1000"}
            if token:
                q["continuation-token"] = token
            url = BUCKET + "?" + urllib.parse.urlencode(q)
            with urllib.request.urlopen(url, timeout=120) as r:
                root = ET.fromstring(r.read())
            for c in root.findall("s3:Contents", NS):
                key = c.find("s3:Key", NS).text
                size = int(c.find("s3:Size", NS).text)
                w.writerow([key, size])
                n += 1
                total += size
            if root.find("s3:IsTruncated", NS).text != "true":
                break
            token = root.find("s3:NextContinuationToken", NS).text
    print(f"objects={n} total_GB={total / 1e9:.1f} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
