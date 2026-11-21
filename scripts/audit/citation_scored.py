"""Which next-citation events are scored in the #30 citation head-to-head (fixed 2026-11-11, before any system is scored).

  new events of query cases        all of them: the primary population (the claim is read here only);
  new events of development cases  a seeded sample of DEV_NEW: used only to choose each system's variant and
                                   never read as a result;
  repeat events of query cases     a seeded sample of QUERY_REPEAT: reported apart (answerable by copying).

Added 2026-11-12 (confirmation, #30): fresh=True names the new events of development cases that are NOT in the
seeded sample. No system had answered them when this was written. They then stand where the query new events
stand (key query_new); the development sample is the same; there are no repeat events.
"""
import numpy as np

SEED, DEV_NEW, QUERY_REPEAT = 20261111, 15000, 5000


def groups(z, fresh=False):
    """Event indices (sorted) of the three scored groups of events.npz."""
    side = z['side'][z['case']]; new = z['new']; rng = np.random.default_rng(SEED)
    dev = np.flatnonzero((side == 1) & new); rep = np.flatnonzero((side == 2) & ~new)
    if fresh:
        sample = np.sort(rng.choice(dev, min(DEV_NEW, len(dev)), replace=False))
        return dict(query_new=np.setdiff1d(dev, sample), development_new=sample, query_repeat=np.zeros(0, dtype=np.int64))
    return dict(query_new=np.flatnonzero((side == 2) & new), development_new=np.sort(rng.choice(dev, min(DEV_NEW, len(dev)), replace=False)),
                query_repeat=np.sort(rng.choice(rep, min(QUERY_REPEAT, len(rep)), replace=False)))


def scored(z, fresh=False):
    """Every scored event; with fresh=True only the fresh development events (the sample was answered before)."""
    return groups(z, True)['query_new'] if fresh else np.sort(np.concatenate(list(groups(z).values())))
