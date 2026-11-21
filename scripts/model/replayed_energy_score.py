"""Bounded score replay; each answer owns its outputs and original input versions.

CUDA captures only the existing tensor program. Host checks, Adam and the typed
forecaster remain eager. cpu_proof exercises buffer ownership without claiming
CUDA capture or permitting a silent device fallback.
"""
from contextlib import contextmanager
from collections import OrderedDict
from threading import Lock

import torch

from model import checked_energy_forecaster as forecaster
from model.energy_score_program import prepare
from model.transient_energy_score import outputs, result
from text.constellation_corpus import need

ORIGINAL = forecaster.energy_loss
ACTIVE = False


def layout(values):
    return tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device,
                  x.requires_grad) for x in values)


def owned_bytes(values):
    storages = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
                for x in values if x is not None}
    return sum(storages.values())


class ReplayEntry:
    def __init__(self, fn, values, *, backend, allowance):
        self.graph = None
        self.inputs = self.values = ()
        self.bytes = 0
        self.fn, self.backend = fn, backend
        need(owned_bytes(values)*2 <= allowance, 'ENERGY_REPLAY_MEMORY')
        self.inputs = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in values)
        try:
            if backend == 'cuda':
                device = values[0].device
                caller = torch.cuda.current_stream(device)
                warm = torch.cuda.Stream(device=device)
                warm.wait_stream(caller)
                with torch.cuda.stream(warm):
                    for _ in range(3): self.fn(*self.inputs)
                caller.wait_stream(warm)
                torch.cuda.synchronize(device)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.values = self.fn(*self.inputs)
                torch.cuda.synchronize(device)
                pool = tuple(self.graph.pool())
                segments = torch.cuda.memory_snapshot()
                need(all('segment_pool_id' in s for s in segments), 'ENERGY_REPLAY_POOL_CENSUS')
                private = sum(s['total_size'] for s in segments if tuple(s['segment_pool_id']) == pool)
                need(private > 0, 'ENERGY_REPLAY_POOL_CENSUS')
                # Private segments include captured outputs/intermediates; inputs
                # are allocated outside that pool. Count both, conservatively.
                self.bytes = private+owned_bytes(self.inputs)
            else:
                self.values = self.fn(*self.inputs)
                self.bytes = owned_bytes((*self.inputs, *self.values))
            need(self.bytes <= allowance, 'ENERGY_REPLAY_MEMORY')
        except BaseException:
            self.close()
            raise

    def run(self, values):
        with torch.no_grad():
            for dst, src in zip(self.inputs, values): dst.copy_(src)
        if self.graph is None: self.values = self.fn(*self.inputs)
        else: self.graph.replay()
        # Neither a pending forward nor its upstream VJP may alias reusable storage.
        with torch.no_grad():
            return tuple(None if x is None else x.detach().clone() for x in self.values)

    def close(self):
        if self.graph is not None:
            torch.cuda.synchronize(self.inputs[0].device)
            self.graph.reset()
        self.graph = None
        self.inputs = self.values = ()
        self.bytes = 0


class ReplayVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, program, *inputs):
        ctx.owner, ctx.program = owner, program
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*inputs)
        return owner.forward(program, inputs)

    @staticmethod
    def backward(ctx, *derivatives):
        need(not torch.is_grad_enabled(), 'ENERGY_REPLAY_HIGHER_ORDER')
        # Accessing saved_tensors invokes PyTorch's original version checks.
        inputs = ctx.saved_tensors
        gradients = ctx.owner.backward(ctx.program, inputs, derivatives, ctx.needs_input_grad[2:])
        return (None, None, *gradients)


class ReplayedEnergy:
    def __init__(self, *, backend='cuda', working_bytes=512 << 20):
        need(backend in ('cuda', 'cpu_proof'), 'ENERGY_REPLAY_BACKEND')
        need(type(working_bytes) is int and working_bytes > 0, 'ENERGY_REPLAY_ALLOWANCE')
        self.backend, self.working_bytes = backend, working_bytes
        self.entries = OrderedDict()
        self.lock = Lock()
        self.closed = self.poisoned = False
        self.stream = None
        self.counts = dict(forwards=0, backwards=0, builds=0, hits=0, evictions=0,
                           peak_owned_bytes=0, peak_entries=0)

    def replay(self, direction, program, values, fn, extra=()):
        need(not self.closed and not self.poisoned, 'ENERGY_REPLAY_CLOSED')
        need(self.lock.acquire(blocking=False), 'ENERGY_REPLAY_CONCURRENT')
        try:
            expected = 'cuda' if self.backend == 'cuda' else 'cpu'
            need(values and all(x.device.type == expected for x in values), 'ENERGY_REPLAY_DEVICE')
            if self.backend == 'cpu_proof':
                need(not torch.cuda.is_initialized(), 'ENERGY_REPLAY_CPU_PROOF_CUDA')
            else:
                current = (values[0].device, torch.cuda.current_stream(values[0].device).cuda_stream)
                need(self.stream is None or current == self.stream, 'ENERGY_REPLAY_STREAM')
                self.stream = current
            key = (direction, program, layout(values), extra)
            if key not in self.entries:
                # Reserve half the allowance before a new capture. Its measured
                # pool is independently limited to that half, so retained pools
                # plus the new pool cannot exceed the total allowance.
                while sum(e.bytes for e in self.entries.values()) > self.working_bytes//2:
                    _, old = self.entries.popitem(last=False)
                    old.close()
                    self.counts['evictions'] += 1
                entry = ReplayEntry(fn, values, backend=self.backend, allowance=self.working_bytes//2)
                self.entries[key] = entry
                self.counts['builds'] += 1
                self.counts['peak_owned_bytes'] = max(self.counts['peak_owned_bytes'],
                                                     sum(e.bytes for e in self.entries.values()))
                self.counts['peak_entries'] = max(self.counts['peak_entries'], len(self.entries))
            else:
                entry = self.entries[key]; self.entries.move_to_end(key)
                self.counts['hits'] += 1
            return entry.run(values)
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self.lock.release()

    def forward(self, program, inputs):
        def compute(*values):
            with torch.no_grad(): return outputs(program(*values), program.roster)
        value = self.replay('forward', program, inputs, compute)
        self.counts['forwards'] += 1
        return value

    def backward(self, program, inputs, derivatives, needed):
        selected = tuple(i for i, g in enumerate(derivatives) if g is not None)
        need(selected, 'ENERGY_REPLAY_NO_DERIVATIVE')
        actual = tuple(x.detach().requires_grad_(yes) for x, yes in zip(inputs, needed))
        values = (*actual, *(derivatives[i] for i in selected))
        count = len(inputs)

        def compute(*buffers):
            leaves, dy = buffers[:count], buffers[count:]
            with torch.enable_grad():
                out = outputs(program(*leaves), program.roster)
                grad = torch.autograd.grad(tuple(out[i] for i in selected),
                    tuple(x for x, yes in zip(leaves, needed) if yes), dy, allow_unused=True)
            it = iter(grad)
            return tuple(next(it) if yes else None for yes in needed)

        value = self.replay('backward', program, values, compute, (tuple(needed), selected))
        self.counts['backwards'] += 1
        return value

    def __call__(self, samples, targets, variances, **kwargs):
        need(not self.closed and not self.poisoned, 'ENERGY_REPLAY_CLOSED')
        program, inputs = prepare(samples, targets, variances, **kwargs)
        if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
            value = ReplayVJP.apply(self, program, *inputs)
        else: value = self.forward(program, inputs)
        return result(value, program.roster)

    def close(self):
        need(self.lock.acquire(blocking=False), 'ENERGY_REPLAY_CONCURRENT')
        try:
            for entry in self.entries.values(): entry.close()
            self.entries.clear(); self.closed = True
        finally: self.lock.release()


@contextmanager
def replayed_energy(**kwargs):
    global ACTIVE
    need(not ACTIVE and forecaster.energy_loss is ORIGINAL, 'ENERGY_REPLAY_ALREADY_INSTALLED')
    owner = ReplayedEnergy(**kwargs)
    forecaster.energy_loss = owner; ACTIVE = True
    try: yield owner
    finally:
        intact = forecaster.energy_loss is owner
        forecaster.energy_loss = ORIGINAL; ACTIVE = False
        owner.close()
        need(intact, 'ENERGY_REPLAY_OWNERSHIP_CHANGED')
