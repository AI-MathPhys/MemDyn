"""Column reader shared by the original washout and pulse workflows."""
import csv
import numpy as np


def selected_matrix(path, columns):
    """Convert only explicitly allowed columns to numbers."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        header = next(rows)
        ix = [header.index(c) for c in columns]
        genes, vals = [], []
        for row in rows:
            genes.append(row[0])
            vals.append([float(row[k]) for k in ix])
    assert len(genes) == len(set(genes))
    return genes, np.array(vals, dtype=float)
