"""Isolate repeated-save host cost and exact CUDA derivative/optimizer behavior."""
import argparse
import gc
import json
import resource
from pathlib import Path
import subprocess
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from lenscommon import take_lease, release_lease
from model.saved_gradient_storage import SavedStorage
from model.shared_saved_gradient_storage import SharedSavedStorage
from model.native_population_training import fingerprint
from audit.surface_device_queue import need, sha, write


class SaveAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *values):
        ctx.save_for_backward(*values)
        return torch.stack([v.sum() for v in values]).sum()

    @staticmethod
    def backward(ctx, derivative):
        return tuple(torch.ones_like(v)*derivative for v in ctx.saved_tensors)


def run(a):
    a.output.mkdir(exist_ok=False)
    before = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    need(not before.strip(), 'SAVED_PROBE_GPU_RESIDENT')
    take_lease('29', 'saved-wrapper-qualification')
    try:
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        cls = SavedStorage if a.arm == 'reference' else SharedSavedStorage
        start = time.perf_counter(); storage = cls(1 << 30, 'cuda:0')
        histories = [[] for _ in range(12)]; outputs = []
        with storage.hooks():
            for step in range(a.positions):
                for history in histories:
                    history.extend(torch.ones(2, 4, device='cuda', requires_grad=True) for _ in range(3))
                    outputs.append(SaveAll.apply(*history))
        torch.cuda.synchronize()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        report = dict(positions=a.positions, arm=a.arm, packs=storage.packs,
            expected_packs=18*a.positions*(a.positions+1), storage=storage.report(),
            peak_rss_bytes=peak, cuda_allocated=torch.cuda.memory_allocated(),
            seconds=time.perf_counter()-start)
        need(storage.packs == report['expected_packs'], 'SAVED_PROBE_COUNT')
        outputs.clear(); histories.clear(); del history; gc.collect()
        need(storage.current == 0, 'SAVED_PROBE_RELEASE')
        if a.arm == 'candidate': need(len(storage.saved) == 0, 'SAVED_PROBE_WEAK_RELEASE')
        # Exact gradients, Adam moments and weights, including repeated backwards.
        torch.manual_seed(171)
        parameter = torch.nn.Parameter(torch.randn(4, device='cuda'))
        opt = torch.optim.AdamW([parameter], lr=.001)
        numerical = []
        for update in range(3):
            opt.zero_grad(set_to_none=True); state = cls(1 << 30, 'cuda:0')
            with state.hooks():
                xs = [parameter*(i+1) for i in range(12)]
                ys = [SaveAll.apply(*xs[:i+1]) for i in range(12)]
                loss = torch.stack(ys).sum()
                early = torch.autograd.grad(ys[-1], parameter, retain_graph=True)[0]
                loss.backward(); opt.step()
                numerical.append(fingerprint((loss, early, parameter.grad, parameter, opt.state_dict())))
            del xs, ys, loss, early; gc.collect()
            need(state.current == 0, 'SAVED_PROBE_BACKWARD_RELEASE')
        controls = {}
        owner = cls(1024, 'cuda:0'); tensor = torch.arange(8., device='cuda')
        saved = owner.pack(tensor); view = owner.pack(tensor[::2])
        need(torch.equal(owner.unpack(view), tensor[::2]), 'SAVED_PROBE_VIEW')
        controls['view_preserved'] = True
        tensor.add_(1)
        try: owner.unpack(saved)
        except ValueError as e: need('GRADIENT_STORAGE_MUTATED' in str(e), 'SAVED_PROBE_MUTATION_CODE')
        else: raise ValueError('SAVED_PROBE_MUTATION_ACCEPTED')
        controls['mutation_refused'] = True
        try: cls(1, 'cuda:0').pack(tensor)
        except ValueError as e: need('GRADIENT_STORAGE_MEMORY' in str(e), 'SAVED_PROBE_MEMORY_CODE')
        else: raise ValueError('SAVED_PROBE_MEMORY_ACCEPTED')
        controls['memory_refused'] = True
        del saved, view; gc.collect(); need(owner.current == 0, 'SAVED_PROBE_CONTROL_RELEASE')
        report.update(complete=True, numerical=numerical, controls=controls,
            code=sha(Path(__file__).parents[1]/'model/shared_saved_gradient_storage.py'),
            acceptance='author-checked')
        write(a.output/'report.json', report)
        print(json.dumps(dict(path=str(a.output), pin=sha(a.output/'report.json'), **report)), flush=True)
    finally: release_lease()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=('reference', 'candidate'), required=True)
    p.add_argument('--positions', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
