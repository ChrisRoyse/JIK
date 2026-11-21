"""Float-reordering equivalence for chunked full-history updates.

Fixed before measurement, never tuned toward a result:
- float tensors: relative Frobenius error <= TENSOR_TOLERANCE, where the
  denominator is max(own norm, FLOOR * norm of its kind (see _group)). Tensors below
  that floor are at float32 rounding level of the group, e.g. attention key
  biases, whose gradient is analytically zero (softmax is shift-invariant). They
  are listed by name with their norms.
- python floats (losses): relative error <= SCALAR_TOLERANCE.
- everything else (ints, strings, bools, integer tensors, structure): exact.
- gradients of attention key biases (`.blocks.<i>.k.bias`) are exactly zero in
  exact arithmetic: q.(k+b) adds the same q.b to every key's score, and softmax
  ignores a common shift. Both runs return only rounding noise there, so two
  noise samples are not compared with each other. Instead BOTH must be at the
  noise level (norm <= FLOOR * gradient norm), which checks the invariance
  itself. Their model values and optimizer moments keep the general rule.
"""
import math
import re

import torch

TENSOR_TOLERANCE = 1e-3
SCALAR_TOLERANCE = 1e-5
FLOOR = 1e-6
INVARIANT = re.compile(r'^/gradients/.*\.blocks\.\d+\.k\.bias$')


def _leaves(value, path=''):
    if isinstance(value, dict):
        for k in sorted(value, key=str):
            yield from _leaves(value[k], f'{path}/{k}')
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _leaves(v, f'{path}/{i}')
    else:
        yield path, value


def _group(path):
    # Scale within one kind: gradients/<param> and model/<param> share their
    # top-level group; nested leaves group by top level + leaf name, so credit
    # end_gradient/gradient/value and Adam exp_avg/exp_avg_sq never share a floor.
    parts = path.split('/')
    if len(parts) <= 3:
        return parts[1] if len(parts) > 1 else ''
    return parts[1]+'/'+parts[-1]


def compare(reference, candidate):
    a, b = list(_leaves(reference)), list(_leaves(candidate))
    if [p for p, _ in a] != [p for p, _ in b]:
        return dict(within=False, reason='structure')
    norms = {}
    for path, x in a:
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            norms[_group(path)] = norms.get(_group(path), 0.)+float(x.double().norm())**2
    norms = {k:math.sqrt(v) for k, v in norms.items()}
    worst_tensor = (0., None); worst_scalar = (0., None); floor = []; exact_failures = []
    invariant = []; invariant_failures = []
    for (path, x), (_, y) in zip(a, b):
        if isinstance(x, torch.Tensor):
            if x.shape != y.shape or x.dtype != y.dtype:
                exact_failures.append(path); continue
            if not x.is_floating_point():
                if not torch.equal(x, y): exact_failures.append(path)
                continue
            own = float(x.double().norm()); limit = FLOOR*norms[_group(path)]
            if INVARIANT.match(path):
                other = float(y.double().norm())
                invariant.append(dict(path=path, reference=own, candidate=other, floor=limit))
                if max(own, other) > limit: invariant_failures.append(path)
                continue
            if own < limit: floor.append(dict(path=path, norm=own, floor=limit))
            denominator = max(own, limit)
            error = float((x.double()-y.double()).norm())/denominator if denominator > 0 else \
                    float((x.double()-y.double()).norm())
            if error > worst_tensor[0]: worst_tensor = (error, path)
        elif isinstance(x, float) and not isinstance(x, bool):
            if not isinstance(y, float): exact_failures.append(path); continue
            error = abs(x-y)/max(abs(x), 1e-30) if x != y else 0.
            if error > worst_scalar[0]: worst_scalar = (error, path)
        elif x != y:
            exact_failures.append(path)
    return dict(within=not exact_failures and not invariant_failures and worst_tensor[0] <= TENSOR_TOLERANCE
                and worst_scalar[0] <= SCALAR_TOLERANCE,
                max_tensor=worst_tensor[0], worst_tensor=worst_tensor[1],
                max_scalar=worst_scalar[0], worst_scalar=worst_scalar[1],
                exact_failures=exact_failures[:20], exact_failure_count=len(exact_failures),
                floor_tensors=floor, group_norms=norms, invariant=invariant,
                invariant_failures=invariant_failures,
                tolerances=dict(tensor=TENSOR_TOLERANCE, scalar=SCALAR_TOLERANCE, floor=FLOOR))
