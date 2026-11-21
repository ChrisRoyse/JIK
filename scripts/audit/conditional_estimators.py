"""Held-out conditional-information lower bounds for D2 (MNLM #12): baseline and stacked forms.

All estimators report the per-row held-out gain g = log2 q(y|Z,X) - log2 q(y|Z)
on outer folds, so a known-zero candidate costs only its fitting noise. They
differ in how q is fitted:

  c1     v1/v2 form: one multinomial logistic regression on the concatenated
         standardized profiles, C = 1 (conditional_admission_assay.nll_bound).
  stack  cross-fitted posterior stacking. Stage 1, per instrument and inside each
         outer training fold only: a multinomial logistic regression with C chosen
         by inner 3-fold log-loss turns the instrument's 24-d profile into its
         6-class log-posterior, out-of-fold on the training rows (inner 5-fold)
         and refitted on all training rows for the test rows. Stage 2: the same
         C-selected regression on the stage-1 readings of the panel, with and
         without the candidate. The panel then costs 6 coordinates per member, not
         24, and each instrument's reading is learned once per fold, not per panel.
         basis 'logp' uses the log-posteriors; 'logpp' adds the posteriors
         themselves, so stage 2 can express a posterior that saturates.

Aggregation over the 5 cross-fitting seeds: 'min' is v1's (minimum over seeds of
each seed's paired-bootstrap 5th percentile); 'mean' averages each row's gain
over seeds first, then takes one paired-bootstrap 5th percentile (999 draws).
Stage-1 readings depend only on (rows, seed, fold, instrument), so callers pass
one cache per row set and every panel and candidate reuses them.
"""
import numpy as np

SEED = 20261031
SEEDS = 5
CS = np.logspace(-4, 2, 7)


def _model(seed):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=CS, cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring='neg_log_loss',
        max_iter=5000, l1_ratios=(0,), use_legacy_attributes=False))


def _logp(model, f, k):
    out = np.full((len(f), k), -27.6)  # ln(1e-12) for a class absent from a training fold
    cls = model.classes_; out[:, cls] = np.log(np.clip(model.predict_proba(f), 1e-12, None)); return out


def folds(y, seed):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED+seed).split(np.zeros(len(y)), y))


def stage1(f, y, train, test, seed, k):
    from sklearn.model_selection import StratifiedKFold
    oof = np.empty((len(train), k))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED+50+seed).split(train, y[train]):
        oof[b] = _logp(_model(seed).fit(f[train[a]], y[train[a]]), f[train[b]], k)
    return oof, _logp(_model(seed).fit(f[train], y[train]), f[test], k)


def reading(cache, key, f, y, seed, fold, train, test, k):
    if (key, seed, fold) not in cache: cache[key, seed, fold] = stage1(f, y, train, test, seed, k)
    return cache[key, seed, fold]


def _basis(r, basis):
    return np.hstack((r, np.exp(r))) if basis == 'logpp' else r


def stacked_gains(features, panel, candidate, y, cache, basis):
    """features: name -> (n, d) on these rows; candidate: a name or (key, array). Returns (seeds, n) gains."""
    k = int(y.max())+1; out = np.empty((SEEDS, len(y)))
    ckey, cval = (candidate, features[candidate]) if isinstance(candidate, str) else candidate
    for seed in range(SEEDS):
        for fold, (train, test) in enumerate(folds(y, seed)):
            zr = [reading(cache, n, features[n], y, seed, fold, train, test, k) for n in panel]
            xr = reading(cache, ckey, cval, y, seed, fold, train, test, k)
            def lp(parts):
                if not parts:
                    prior = np.bincount(y[train], minlength=k)/len(train); return np.log2(prior[y[test]])
                tr = np.hstack([_basis(p[0], basis) for p in parts]); te = np.hstack([_basis(p[1], basis) for p in parts])
                m = _model(seed).fit(tr, y[train]); return _logp(m, te, k)[np.arange(len(test)), y[test]]/np.log(2)
            out[seed, test] = lp(zr+[xr])-lp(zr)
    return out


def c1_gains(zfeat, xfeat, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k = int(y.max())+1; joint = xfeat if zfeat is None else np.hstack((zfeat, xfeat)); out = np.empty((SEEDS, len(y)))
    for seed in range(SEEDS):
        for train, test in folds(y, seed):
            def lp(f):
                if f is None:
                    prior = np.bincount(y[train], minlength=k)/len(train); return np.log2(prior[y[test]])
                m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(f[train], y[train])
                return _logp(m, f[test], k)[np.arange(len(test)), y[test]]/np.log(2)
            out[seed, test] = lp(joint)-lp(zfeat)
    return out


def aggregate(gains, how):
    if how == 'mean':
        g = gains.mean(0); boot = g[np.random.default_rng(SEED+100).integers(0, len(g), (999, len(g)))].mean(1)
        return dict(estimate=float(g.mean()), lower=float(np.quantile(boot, .05)), seeds=gains.mean(1).tolist())
    lowers = []
    for seed, g in enumerate(gains):
        boot = g[np.random.default_rng(SEED+100+seed).integers(0, len(g), (999, len(g)))].mean(1)
        lowers.append(float(np.quantile(boot, .05)))
    return dict(estimate=float(gains.mean()), lower=float(min(lowers)), seeds=gains.mean(1).tolist())
