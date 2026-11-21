"""Versioned live-process fixture correction; pinned production queue stays intact."""
import argparse
import hashlib
import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import legal_answer_source_queue as original
from audit.surface_device_queue import need, sha, write

ORIGINAL_PIN = '14e52108c38e8bca3ec1cbbf9cc2ce0343fc54079644995235bf37fb80704406'
OLD = "lambda:ready(cfg['wait'])"
NEW = "lambda:ready(dict(pid=os.getpid(),starttime=identity(os.getpid())))"


def corrected_probe():
    need(sha(original.__file__) == ORIGINAL_PIN, 'LIVE_FIXTURE_ORIGINAL_CHANGED')
    source = inspect.getsource(original.probe)
    need(source.count(OLD) == 1, 'LIVE_FIXTURE_MATCH_COUNT')
    corrected = source.replace(OLD, NEW)
    namespace = {}
    exec(compile(corrected, __file__+'::probe', 'exec'), original.__dict__, namespace)
    return namespace['probe'], dict(adapter_pin=sha(__file__), original_pin=ORIGINAL_PIN,
        old_expression=OLD, new_expression=NEW,
        probe_source_pin=hashlib.sha256(corrected.encode()).hexdigest())


def run(a):
    replacement, binding = corrected_probe()
    if a.mode == 'run':
        proof = original.read(a.proof/'fixture.json', sha(a.proof/'fixture.json'))
        need(proof == binding, 'LIVE_FIXTURE_PROOF_BINDING')
    a.output.mkdir(exist_ok=False)
    write(a.output/'fixture.json', binding)
    (a.output/'fixture-driver.py').write_bytes(Path(__file__).read_bytes())
    previous = original.probe
    try:
        original.probe = replacement
        original.run(a)
        need(sha(__file__) == binding['adapter_pin'], 'LIVE_FIXTURE_ADAPTER_CHANGED')
    except BaseException as e:
        write(a.output/'failure.json', dict(error=repr(e))); raise
    finally:
        intact = original.probe is replacement
        original.probe = previous
        need(intact, 'LIVE_FIXTURE_BINDING_CHANGED')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('probe', 'run'), required=True)
    p.add_argument('--root', type=Path, default=original.ROOT)
    p.add_argument('--output', type=Path, required=True)
    for n in ('authority', 'proof'): p.add_argument('--'+n, type=Path)
    for n in ('pin', 'proof-pin'): p.add_argument('--'+n)
    run(p.parse_args())
