"""Standalone NIST/ITL StRD Chwirut2 data loader (stdlib only).

Data format (NIST StRD ASCII): a header, certified values, then a data block
under the line 'Data:  y             x' listing rows of  y  x  in E-notation.
The model studied is  y = exp(-b1*x) / (b2 + b3*x) + e  (3 parameters).
"""
import hashlib


def load(path):
    rows = []
    started = False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not started:
                if s.startswith("Data:") and "y" in s and "x" in s:
                    started = True
                continue
            if not s:
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                y = float(parts[0])
                x = float(parts[1])
            except ValueError:
                # reached trailing block / non-numeric line -> stop data scan
                if not any(ch.isdigit() for ch in parts[0]):
                    break
                continue
            rows.append((x, y))
    return rows


def data_sha256(rows):
    """Deterministic sha256 over the canonical (x,y) data block, 6-decimal."""
    h = hashlib.sha256()
    for x, y in sorted(rows):
        h.update(("%.6f %.6f\n" % (x, y)).encode("ascii"))
    return h.hexdigest()


def split(rows, threshold=5.0):
    train = [(x, y) for (x, y) in rows if x < threshold]
    hold = [(x, y) for (x, y) in rows if x >= threshold]
    return train, hold


if __name__ == "__main__":
    r = load("Chwirut2.dat")
    print("n =", len(r))
    print("x range", min(x for x, _ in r), max(x for x, _ in r))
    tr, ho = split(r)
    print("train", len(tr), "holdout", len(ho))
    print("data_sha256", data_sha256(r))
    print("holdout x", [x for x, _ in ho])
