"""Opt-in total-credit capture during the training backward traversal.

The independent END-credit traversal and all caller gates remain unchanged.
Never installed by default: callers must qualify their runtime and population.
"""
from contextlib import contextmanager
import time

from model import answer_full_history as reference


def backward(model, opt, item, step, policy, request, target, full):
    if not full:
        return ORIGINAL(model, opt, item, step, policy, request, target, full)
    first, captured, handles, phases = {}, {}, [], {}
    torch, need, cpu = reference.torch, reference.need, reference.cpu
    def forward_hook(name):
        def save(module, args, output):
            if name not in first:
                first[name] = output
        return save
    def gradient_hook(name):
        def save(gradient):
            need(name not in captured, 'REUSED_CREDIT_DUPLICATE')
            captured[name] = gradient.detach().clone()
            # Returning None preserves the original gradient.
        return save
    try:
        for name, projection in model.forecaster.predictor.projectors.items():
            handles.append(projection.register_forward_hook(forward_hook(name)))
        start = time.perf_counter()
        total, end, records = reference.forward(model, item, step, policy, request, target)
        phases['forward'] = time.perf_counter() - start
        need(set(first) == set(model.roster) and all(t.requires_grad for t in first.values()),
             'FULL_HISTORY_EARLY_GRAPH')
        start = time.perf_counter()
        ends = torch.autograd.grad(end, tuple(first.values()), retain_graph=True)
        phases['credit_probe'] = time.perf_counter() - start
        for name, tensor in first.items():
            handles.append(tensor.register_hook(gradient_hook(name)))
        start = time.perf_counter()
        total.backward()
        need(set(captured) == set(first), 'REUSED_CREDIT_MISSING')
        credit = {name: dict(value=cpu(t), requires_grad=True,
                            end_gradient=cpu(e), gradient=cpu(captured[name]))
                  for (name, t), e in zip(first.items(), ends)}
        need(all(bool(r['end_gradient'].abs().any()) and bool(r['gradient'].abs().any())
                 for r in credit.values()), 'FULL_HISTORY_DISCONNECTED_CONTEXT')
        gradients = cpu({name: p.grad for name, p in model.named_parameters()})
        phases['backward'] = time.perf_counter() - start
        return dict(records=records), gradients, credit, phases
    finally:
        for handle in handles:
            handle.remove()
        first.clear()
        captured.clear()


ORIGINAL = reference.backward


@contextmanager
def reused_credit():
    reference.need(reference.backward is ORIGINAL, 'REUSED_CREDIT_POLICY_CONFLICT')
    reference.backward = backward
    try:
        yield
    finally:
        intact = reference.backward is backward
        reference.backward = ORIGINAL
        reference.need(intact, 'REUSED_CREDIT_POLICY_CHANGED')
