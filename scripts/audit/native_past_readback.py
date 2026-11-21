"""Cold original-forward/optimizer replay of the past-mask candidate's saved bytes."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import native_past_qualification as producer
from audit.checked_energy_readback import same
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import file_sha, need


def load(root, pin):
    need(file_sha(root/'report.json') == pin, 'PAST_REPORT_PIN')
    r = json.loads((root/'report.json').read_bytes())
    need(r['schema'] == 'native-past-qualification-v1' and r['complete'] and r['device'] == 'cpu'
         and r['all_exact'] and not r['gpu_qualified'] and not r['promoted'], 'PAST_REPORT_SCOPE')
    for n,p in r['code'].items(): need(file_sha(producer.REPO/n) == p, 'PAST_CODE_PIN')
    for n,p in r['files'].items(): need(file_sha(root/n) == p['sha256'], 'PAST_FILE_PIN')
    return r


def run(a):
    began = tick = time.perf_counter(); a.output.mkdir(exist_ok=False)
    producer.existing.original.configure('cpu'); r = load(a.source, a.pin)
    source, bundle, target, items = producer.existing.cohort.sources(a.root)
    need(source['bundle_state'] == r['source_state'], 'PAST_SOURCE_STATE')
    phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
    frozen = fingerprint(target.state_dict()); pairs = replays = 0; records = {}
    for architecture in producer.existing.base.ARCHITECTURES:
        model, opt = producer.make(bundle, target, architecture); records[architecture] = []
        for step,item in enumerate(items):
            values = {arm:producer.existing.original.checked(a.source, f'{architecture}-{arm}-{step+1}.pt',
                      r['files'][f'{architecture}-{arm}-{step+1}.pt']) for arm in ('reference', 'candidate')}
            same(values['reference'], values['candidate']); pairs += 1
            record, gradients, noise = producer.reference.update(model, opt, item, step, r['policy'], target=target)
            same(producer.existing.original.payload(model, opt, record, gradients, noise), values['reference']); replays += 1
            old = None if step == 0 else producer.existing.original.checked(a.source, f'{architecture}-candidate-{step}.pt',
                                          r['files'][f'{architecture}-candidate-{step}.pt'])
            child, optimizer = producer.make(bundle, target, architecture, old, step)
            record, gradients, noise = producer.candidate.update(child, optimizer, item, step, r['policy'], target=target)
            same(producer.existing.original.payload(child, optimizer, record, gradients, noise), values['candidate']); replays += 1
            records[architecture].append(fingerprint(values['candidate']))
        need(records[architecture] == r['cases'][architecture], 'PAST_CENSUS')
        print(json.dumps(dict(architecture=architecture, exact_pairs=5, replayed_updates=10)), flush=True)
    phases['original_replay_and_candidate_restart'] = time.perf_counter()-tick; tick = time.perf_counter()
    cache = producer.existing.original.checked(a.source, 'cache.pt', r['files']['cache.pt'])
    same(cache, producer.cache_proof(bundle, target, items[0]))
    negatives = dict(report_pin=producer.refuse(lambda:load(a.source, '0'*64)),
                     signed_zero=producer.refuse(lambda:same(torch.tensor([-0.]), torch.tensor([0.]))))
    need(fingerprint(target.state_dict()) == frozen and not torch.cuda.is_initialized(), 'PAST_COLD_FINAL')
    load(a.source, a.pin)
    phases['cache_controls_and_final_readback'] = time.perf_counter()-tick
    elapsed = time.perf_counter()-began
    need(.9 <= sum(phases.values())/elapsed <= 1.000001, 'PAST_COLD_PHASE_ACCOUNTING')
    report = dict(schema='native-past-readback-v1', complete=True, source=str(a.source), source_pin=a.pin,
        source_state=r['source_state'], code=r['code'], paired_states=pairs, replayed_updates=replays,
        records=records, negatives=negatives, cache_controls=cache['negative_controls'], all_exact=True,
        device='cpu', gpu_qualified=False, promoted=False, phases=phases, seconds=elapsed,
        acceptance='author-checked only')
    write_committed(a.output/'report.json', report)
    print(json.dumps(dict(pin=file_sha(a.output/'report.json'), pairs=pairs, replays=replays, seconds=elapsed)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('root','source','output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--pin', required=True); args = p.parse_args()
    try: run(args)
    except BaseException as error:
        if args.output.exists(): write_committed(args.output/'failure.json', dict(error=type(error).__name__, detail=str(error)))
        raise
