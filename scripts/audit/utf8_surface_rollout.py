"""Two declared autonomous atom rollouts from real, frozen CPU proof checkpoints."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
               str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import free_task_surface as previous
from audit.utf8_surface_selection import source
from claims.process_conditions import write_committed as write
from model.answer_surface_input import predicted_atom
from model.complete_answer_trace import replay
from model.native_population_training import fingerprint
from model.task_surface_scoring import native_pin
from model.utf8_surface_stream import render_atom
from text.constellation_corpus import canonical, digest, file_sha, need

SELECTION = (('parent', 0), ('corrected', 6))
NEW = ('model/utf8_surface_selection.py', 'model/utf8_surface_stream.py',
       'audit/utf8_surface_rollout.py')


def restore(a):
    root, cold = source(a.source, a.pin)
    r = previous.paired.previous.contract.read(a.surface, a.surface_pin)
    need(r['complete'] and not r['gpu_used'] and not r['full_training'] and
         r['reference_visible'] is False and r['optimizer_updates'] == 0, 'UTF8_ROLLOUT_SCOPE')
    args = SimpleNamespace(cuda=False, qualification=False, request=Path(r['request']['path']),
        pin=r['request']['pin'], generated=Path(r['generated']['path']),
        generated_pin=r['generated']['pin'], **{'corpus_'+k:Path(v) if k in
        ('plan', 'run', 'readback') else v for k, v in r['corpus'].items() if k != 'full'})
    m, cases, binding, parent, correction, sizes = previous.load(args)
    try:
        need(binding == r['source'] and correction.receipt == r['decoder'], 'UTF8_ROLLOUT_BINDING')
        models = dict(parent=parent.model, corrected=correction.model)
        pins = {name:fingerprint(model.state_dict()) for name, model in models.items()}
        need(pins == r['decoder_pins'] and all(pins[n] == cold['results'][n]['model']
             for n in pins), 'UTF8_ROLLOUT_WEIGHTS')
        casepath, case = cases[0]
        ref = case['traces'][0]
        need(case['case'] == cold['case'] and ref == cold['selection'], 'UTF8_ROLLOUT_SELECTION')
        request = json.loads((root/'corrected/request.json').read_bytes())
        need(request['trace'] == ref['pin'] and request['region_sizes'] == sizes and
             request['trace_path'] == str(casepath/ref['path']), 'UTF8_ROLLOUT_NATIVE_REQUEST')
        return root, cold, r, m, cases, models, pins, parent, correction, request
    except BaseException:
        correction.close(); parent.close(); raise


def selected_native(request, models):
    found = {}; total = 0
    for event in replay(Path(request['trace_path']), request['trace']):
        if event['kind'] != 'constellation':
            continue
        for arm, index in SELECTION:
            if total == index:
                model = models[arm]
                atom = predicted_atom(event, model.specs, model.config,
                    region_pin=request['region_pin'], region_sizes=request['region_sizes'],
                    trace_pin=request['trace'], position=index)
                found[arm] = atom.slots
        total += 1
    need(set(found) == {n for n, _ in SELECTION}, 'UTF8_ROLLOUT_MISSING_ATOM')
    return found


def collect(model, slots, arm, index, output, binding):
    output.mkdir()
    request = dict(schema='utf8-free-atom-v1', arm=arm, atom=index, binding=binding,
                   native=native_pin(slots), reference_visible=False,
                   max_prefix=model.config.max_prefix, stride=16)
    chain = write(output/'request.json', request)
    records = size = changes = 0; terminal = None
    generator = render_atom(model, slots, protected=arm == 'corrected', capture_logits=True)
    try:
        with ((output/'events.jsonl').open('xb') as idx,
              (output/'surface.bin').open('xb') as raw,
              (output/'logits.bin').open('xb') as log):
            for row in generator:
                row = dict(row); logits = row.pop('logits')
                blob = logits.numpy().astype('<f4', copy=False).tobytes()
                row.update(ordinal=records, previous=chain,
                           logits=dict(offset=log.tell(), bytes=len(blob), sha256=digest(blob)))
                need(log.write(blob) == len(blob), 'UTF8_ROLLOUT_SHORT_WRITE')
                if row['kind'] == 'byte':
                    need(raw.write(bytes([row['value']])) == 1, 'UTF8_ROLLOUT_SHORT_WRITE')
                    size += 1
                else:
                    terminal = row['kind']
                changes += row['selection']['changed']
                chain = digest(canonical(row)); row['chain'] = chain
                idx.write(canonical(row)+b'\n'); records += 1
                if records % 1024 == 0:
                    idx.flush(); raw.flush(); log.flush()
                    print(json.dumps(dict(arm=arm, decisions=records, bytes=size, changes=changes)), flush=True)
            for f in (idx, raw, log):
                f.flush(); os.fsync(f.fileno())
        need(terminal is not None, 'UTF8_ROLLOUT_NO_TERMINAL')
    finally:
        generator.close()
    result = dict(complete=True, schema='utf8-free-atom-v1', arm=arm, atom=index,
                  records=records, bytes=size, changes=changes, terminal=terminal, chain=chain,
                  files={n:file_sha(output/n) for n in ('request.json', 'events.jsonl',
                                                      'surface.bin', 'logits.bin')},
                  atom_ended=terminal == 'atom_end', answer_ended=False,
                  semantic_validity_established=False, serving=False)
    pin = write(output/'report.json', result)
    return dict(path=output.name, pin=pin, **result)


def run(a):
    began = tick = time.perf_counter(); a.output.mkdir(exist_ok=False)
    root, cold, original, m, cases, models, pins, parent, correction, request = restore(a)
    try:
        code = {n:file_sha(previous.paired.BASE/n) for n in NEW}
        extra = [a.source, a.surface, root/'report.json', root/'corrected/request.json']
        opened = previous.private_guard(cases, a.output, extra)
        slots = selected_native(request, models)
        phases = dict(restore_native=time.perf_counter()-tick); tick = time.perf_counter()
        results = []
        for arm, index in SELECTION:
            binding = dict(source=a.pin, original_surface=a.surface_pin, model=pins[arm],
                           trace=request['trace'], region=request['region_pin'], code=code)
            results.append(collect(models[arm], slots[arm], arm, index, a.output/arm, binding))
        phases['generation'] = time.perf_counter()-tick; tick = time.perf_counter()
        parent.fresh(); correction.fresh()
        need({n:fingerprint(model.state_dict()) for n, model in models.items()} == pins,
             'UTF8_ROLLOUT_WEIGHTS_CHANGED')
        need(all(file_sha(previous.paired.BASE/n) == pin for n, pin in code.items()),
             'UTF8_ROLLOUT_CODE_CHANGED')
        forbidden = previous.paired.P/'answer-native-plan-v1-20261023/report.json'
        try:
            forbidden.read_bytes()
        except ValueError as e:
            need('FREE_TASK_PRIVATE_OPEN' in str(e), 'UTF8_ROLLOUT_PRIVATE_ERROR')
        else:
            raise ValueError('MNLM_UTF8_ROLLOUT_PRIVATE_ACCEPTED')
        need(not torch.cuda.is_initialized(), 'UTF8_ROLLOUT_CPU_ONLY')
        phases['seal'] = time.perf_counter()-tick
        seconds = time.perf_counter()-began
        need(.9 <= sum(phases.values())/seconds <= 1.001, 'UTF8_ROLLOUT_PHASES')
        result = dict(complete=True, acceptance='author-checked', source=str(a.source), source_pin=a.pin,
                      surface=str(a.surface), surface_pin=a.surface_pin, code=code, results=results,
                      decoder_pins=pins, selection=SELECTION, full_training=False, gpu_used=False,
                      optimizer_updates=0, encoder_calls=0, reference_visible=False,
                      private_reference_refused=True, opened_zfs_paths=sorted(opened),
                      autonomous_generation=True, answer_ended=False,
                      semantic_validity_established=False, phases=phases, seconds=seconds,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        pin = write(a.output/'report.json', result)
        print(json.dumps(dict(complete=True, pin=pin, seconds=seconds,
                             results=[{k:r[k] for k in ('arm','bytes','changes','terminal')} for r in results])), flush=True)
    finally:
        correction.close(); parent.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('source','surface','output'):
        p.add_argument('--'+n, type=Path, required=True)
    for n in ('pin','surface-pin'):
        p.add_argument('--'+n, required=True)
    a = p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    try:
        run(a)
    except BaseException as e:
        if a.output.exists():
            write(a.output/'failure.json', dict(error=repr(e)))
        raise
