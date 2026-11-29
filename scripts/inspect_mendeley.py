"""Show how the downloaded dataset is organised, so the loader config can be filled in.

    python scripts/inspect_mendeley.py data/raw/mendeley_ckwc76xr2z

Paste the whole output into the chat.
"""
import collections
import os
import sys


def preview(path):
    ext = os.path.splitext(path)[1].lower()
    print(f"\n--- {path}")
    try:
        if ext in (".csv", ".txt", ".tsv"):
            with open(path, errors="replace") as f:
                lines = [next(f, "") for _ in range(4)]
            print("first lines:", *[repr(l[:120]) for l in lines], sep="\n  ")
            n = sum(1 for _ in open(path, errors="replace"))
            print("total lines:", n)
        elif ext == ".mat":
            from scipy.io import loadmat
            d = loadmat(path)
            for k, v in d.items():
                if not k.startswith("__"):
                    print(f"  key {k!r}: shape {getattr(v, 'shape', None)} dtype {getattr(v, 'dtype', None)}")
        elif ext == ".npy":
            import numpy as np
            a = np.load(path, allow_pickle=False)
            print("  shape", a.shape, "dtype", a.dtype)
        elif ext in (".xlsx", ".xls"):
            import pandas as pd
            df = pd.read_excel(path, header=None, nrows=5)
            print("  first rows:\n", df.to_string())
        else:
            print("  (no preview for this type)")
    except Exception as e:
        print("  could not read:", repr(e))


def main(root):
    files = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs]
    if not files:
        sys.exit(f"No files under {root}")
    print(f"{len(files)} files under {root}")
    print("extensions:", dict(collections.Counter(os.path.splitext(f)[1].lower() for f in files)))
    print("\nfirst 15 paths:")
    for f in sorted(files)[:15]:
        print("  ", os.path.relpath(f, root))
    print("\nunique names per folder level (first 12 each):")
    levels = collections.defaultdict(set)
    for f in files:
        parts = os.path.relpath(f, root).split(os.sep)
        for i, p in enumerate(parts[:4]):
            levels[i].add(p)
    for i in sorted(levels):
        s = sorted(levels[i])
        print(f"  level {i}: {len(s)} unique, e.g. {s[:12]}")
    seen = set()
    for f in sorted(files):
        ext = os.path.splitext(f)[1].lower()
        if ext not in seen:
            seen.add(ext)
            preview(f)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/mendeley_ckwc76xr2z")
