"""Tie-inclusive Runge-style donors; diagnostic only, not a conditional-null certificate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 20261025
NEIGHBORS = (5, 15, 30, "all")
DRAWS = 19


def require(ok, code):
    if not ok:
        raise ValueError("MNLM_LOCAL_NULL_" + code)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def distance(blocks):
    """Complete typed blocks; float32 reference Chebyshev, bounded row temporary."""
    require(bool(blocks), "MISSING_BLOCKS")
    arrays = [np.asarray(b, np.float32) for b in blocks]
    n = len(arrays[0])
    require(all(b.ndim == 2 and len(b) == n and np.isfinite(b).all()
                for b in arrays), "GEOMETRY")
    out = np.zeros((n, n), np.float32)
    for b in arrays:
        for i in range(n):
            np.maximum(out[i], np.abs(b - b[i]).max(axis=1), out=out[i])
    return out


def neighborhoods(dz, k):
    """k includes self; exact boundary ties expand the donor set without jitter."""
    n = len(dz)
    require(dz.shape == (n, n) and np.isfinite(dz).all() and
            np.array_equal(np.diag(dz), np.zeros(n)), "DISTANCE_MATRIX")
    order = n if k == "all" else k
    require(isinstance(order, int) and 1 <= order <= n, "NEIGHBOR_COUNT")
    radius = np.partition(dz, order - 1, axis=1)[:, order - 1]
    members = [np.flatnonzero(row <= r) for row, r in zip(dz, radius)]
    return radius, members


def donors(members, population, k_index, draw):
    """Algorithm 1 unused-donor preference; reuse last donor if all are used.

    This tie-inclusive adaptation visits every eligible member, even when the
    boundary expands beyond nominal k. X is reassigned; Y and Z stay unchanged.
    """
    rng = np.random.default_rng(np.random.SeedSequence([SEED, population, k_index, draw]))
    choices = [rng.permutation(row) for row in members]
    used = np.zeros(len(members), bool)
    result = np.empty(len(members), np.int64)
    for i in rng.permutation(len(members)):
        choice = choices[i][-1]
        for j in choices[i]:
            choice = j
            if not used[j]:
                break
        result[i] = choice
        used[choice] = True
    return result


def validate_donors(mapping, dz, radius):
    n = len(dz)
    require(mapping.shape == (n,) and mapping.dtype.kind in "iu" and
            np.all((mapping >= 0) & (mapping < n)), "DONOR_INDEX")
    require(np.all(dz[np.arange(n), mapping] <= radius), "DONOR_OUTSIDE_NEIGHBORHOOD")


def counts(d, labels):
    """Calyx k=3 sufficient statistics; refuse zero same-class radius, never jitter."""
    n = len(labels)
    values = np.empty((n, 3), np.int64)
    radii = np.empty(n, np.float32)
    for i in range(n):
        row = d[i].copy()
        row[i] = np.inf
        same = labels == labels[i]
        require(int(same.sum()) > 3, "CLASS_SUPPORT")
        radius = np.partition(row[same], 2)[2]
        require(np.isfinite(radius) and radius > 0, "DEGENERATE_RADIUS")
        values[i] = ((row[same] <= radius).sum(), same.sum(), (row <= radius).sum())
        radii[i] = radius
    return values, radii


def distribution(values):
    values = np.asarray(values)
    return dict(min=float(values.min()), median=float(np.median(values)),
                mean=float(values.mean()), max=float(values.max()))


def donor_stats(mapping, dz, x):
    n = len(mapping)
    multiplicity = np.bincount(mapping, minlength=n)
    return dict(self_donors=int(np.sum(mapping == np.arange(n))),
                reused_donors=int(n - np.count_nonzero(multiplicity)),
                largest_donor_multiplicity=int(multiplicity.max()),
                conditioning_displacement=distribution(dz[np.arange(n), mapping]),
                candidate_mean_max_abs_drift=float(np.max(np.abs(x[mapping].mean(0) - x.mean(0)))))


def summarize(rows, observed):
    valid = [r["signed_bits"] for r in rows if r["status"] == "measured"]
    return dict(draws=len(rows), measured=len(valid), refused=len(rows)-len(valid),
                surrogate=distribution(valid) if valid else None,
                observed_minus_median=float(observed-np.median(valid)) if valid else None,
                tail_fraction=float(np.mean(np.asarray(valid) >= observed)) if valid else None,
                tail_denominator=len(valid), p_value=None,
                conditional_null_certified=False)
