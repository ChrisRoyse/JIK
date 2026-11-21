"""Cold original-forward replay of autonomous UTF-8 output, not saved-prefix scoring."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
               str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import utf8_surface_rollout as producer
from audit.utf8_surface_selection_readback import REPRESENTATIVES, decoder, oracle, state
from claims.process_conditions import write_committed as write
from model.free_answer_surface import rows
from model.native_population_training import fingerprint
from model.task_surface_scoring import native_pin
from text.constellation_corpus import canonical, digest, file_sha, need

FILES = ('request.json', 'events.jsonl', 'surface.bin', 'logits.bin')


def atom(model, slots, root, pin, expected_request, masks):
    need(file_sha(root/'report.json') == pin, 'UTF8_FREE_COLD_PIN')
    r = json.loads((root/'report.json').read_bytes())
    need(r['complete'] and r['schema'] == 'utf8-free-atom-v1' and not r['answer_ended']
         and not r['semantic_validity_established'] and not r['serving']
         and r['atom_ended'] == (r['terminal'] == 'atom_end'), 'UTF8_FREE_COLD_SCOPE')
    need(set(r['files']) == set(FILES), 'UTF8_FREE_COLD_FILES')
    for name in FILES:
        need(file_sha(root/name) == r['files'][name], 'UTF8_FREE_COLD_FILE_PIN')
    need(json.loads((root/'request.json').read_bytes()) == expected_request,
         'UTF8_FREE_COLD_REQUEST')
    prefix = deque([256], maxlen=model.config.max_prefix)
    d = decoder(); h = hashlib.sha256(); size = count = changes = 0
    chain = r['files']['request.json']; terminal = None
    with ((root/'events.jsonl').open() as idx, (root/'surface.bin').open('rb') as raw,
          (root/'logits.bin').open('rb') as logits_file):
        for line in idx:
            need(terminal is None, 'UTF8_FREE_COLD_AFTER_EOS')
            row = json.loads(line); seal = row.pop('chain')
            need(row['ordinal'] == count and row['previous'] == chain
                 and digest(canonical(row)) == seal, 'UTF8_FREE_COLD_CHAIN')
            ref = row['logits']
            need(ref['offset'] == logits_file.tell() and ref['bytes'] == 1032, 'UTF8_FREE_COLD_FRAME')
            blob = logits_file.read(1032)
            need(len(blob) == 1032 and digest(blob) == ref['sha256'], 'UTF8_FREE_COLD_LOGIT_HASH')
            saved = torch.frombuffer(bytearray(blob), dtype=torch.float32)
            left = max(0, (size//16)*16-(model.config.max_prefix-16)); n = size+1-left
            need(0 < n <= len(prefix), 'UTF8_FREE_COLD_PREFIX')
            ids = list(prefix)[-n:]
            with torch.no_grad():
                direct = model(torch.tensor([ids], dtype=torch.int64), slots,
                    offsets=torch.tensor([left], dtype=torch.int64))['logits'][0,-1].cpu()
            need(torch.equal(direct, saved) and bool(direct.isfinite().all()), 'UTF8_FREE_COLD_LOGITS')
            values = direct.tolist(); before = state(d)
            raw_token = max(range(258), key=values.__getitem__)
            token = max((i for i in range(258) if masks[before][i]), key=values.__getitem__)
            d.decode(b'' if token == 257 else bytes([token]), final=token == 257)
            status = ('empty_refusal' if size == 0 else 'atom_eos') if token == 257 else 'byte'
            selection = dict(grammar='rfc3629-utf8-v1', raw_token=raw_token, token=token,
                changed=raw_token != token, state_before=before, state_after=state(d),
                status=status, bytes=size+(token != 257), semantic_validity_established=False)
            expected = dict(position=size, token=token, offset=left, prefix=ids, selection=selection,
                            validity='unassessed', serving=False, ordinal=count, previous=chain, logits=ref)
            if token == 257:
                terminal = 'atom_end' if size else 'refuse'
                expected.update(kind=terminal, code=None if size else 'SURFACE_STREAM_EMPTY',
                                bytes=size, sha256=h.hexdigest())
            else:
                b = bytes([token]); need(raw.read(1) == b, 'UTF8_FREE_COLD_BYTE')
                h.update(b); prefix.append(token); size += 1
                expected.update(kind='byte', value=token, utf8_prefix_valid=True)
            need(row == expected, 'UTF8_FREE_COLD_DECISION')
            count += 1; changes += raw_token != token; chain = seal
        need(raw.read(1) == logits_file.read(1) == b'', 'UTF8_FREE_COLD_EXTRA_BYTES')
    expected = dict(records=count, bytes=size, changes=changes, terminal=terminal, chain=chain,
                    atom_ended=terminal == 'atom_end', answer_ended=False)
    need(terminal is not None and all(r[k] == v for k,v in expected.items()), 'UTF8_FREE_COLD_TERMINAL')
    need(file_sha(root/'report.json') == pin, 'UTF8_FREE_COLD_CHANGED')
    return expected


def compare_old(oldroot, oldpin, newroot, index, expected_native):
    shared = 0; changed = None; total = 0; active = True
    with (newroot/'events.jsonl').open() as new:
        for row, logits in rows(oldroot, oldpin):
            if row.get('atom') == index and row['kind'] == 'atom_start':
                need(row['native'] == expected_native, 'UTF8_FREE_COLD_ORIGINAL_NATIVE')
            if row.get('atom') != index or logits is None:
                continue
            total += 1
            if not active:
                continue
            other = json.loads(new.readline())
            need(all(row[k] == other[k] for k in ('position', 'offset', 'prefix'))
                 and row['token'] == other['selection']['raw_token']
                 and row['logits']['sha256'] == other['logits']['sha256'], 'UTF8_FREE_COLD_COMMON_PREFIX')
            shared += 1
            if row['token'] != other['token']:
                changed = dict(position=row['position'], original=row['token'], candidate=other['token'])
                active = False
        if active:
            need(new.read() == '', 'UTF8_FREE_COLD_VALID_CONTROL_CHANGED')
    return dict(old_decisions=total, identical_raw_logit_prefix=shared, first_changed_choice=changed,
                all_choices_unchanged=active)


def run(a):
    began = tick = time.perf_counter(); a.output.mkdir(exist_ok=False)
    need(file_sha(a.input/'report.json') == a.pin, 'UTF8_FREE_COLD_PRODUCER_PIN')
    r = json.loads((a.input/'report.json').read_bytes())
    need(r['complete'] and r['autonomous_generation'] and not r['full_training'] and
         not r['gpu_used'] and r['reference_visible'] is False and
         r['selection'] == [list(v) for v in producer.SELECTION], 'UTF8_FREE_COLD_PRODUCER_SCOPE')
    args = SimpleNamespace(source=Path(r['source']), pin=r['source_pin'],
        surface=Path(r['surface']), surface_pin=r['surface_pin'])
    root, cold, original, m, cases, models, pins, parent, correction, request = producer.restore(args)
    try:
        need(pins == r['decoder_pins'], 'UTF8_FREE_COLD_MODELS')
        for name, pin in r['code'].items():
            need(file_sha(producer.previous.paired.BASE/name) == pin, 'UTF8_FREE_COLD_CODE')
        extra = [a.input/'report.json', args.source, args.surface, root/'report.json',
                 root/'corrected/request.json']
        for arm, _ in producer.SELECTION:
            extra.extend(a.input/arm/name for name in (*FILES, 'report.json'))
            extra.extend(root/arm/name for name in (*FILES, 'report.json'))
        opened = producer.previous.private_guard(cases, a.output, extra)
        slots = producer.selected_native(request, models)
        masks = [[oracle(prefix,t) for t in range(258)] for prefix in REPRESENTATIVES]
        phases = dict(restore=time.perf_counter()-tick); tick = time.perf_counter()
        checked = {}; compared = {}; expected_requests = {}
        for (arm,index), ref in zip(producer.SELECTION, r['results'], strict=True):
            need(ref['path'] == arm and ref['atom'] == index, 'UTF8_FREE_COLD_SELECTION')
            binding = dict(source=args.pin, original_surface=args.surface_pin, model=pins[arm],
                           trace=request['trace'], region=request['region_pin'], code=r['code'])
            expected = dict(schema='utf8-free-atom-v1', arm=arm, atom=index, binding=binding,
                native=native_pin(slots[arm]), reference_visible=False,
                max_prefix=models[arm].config.max_prefix, stride=16)
            expected_requests[arm] = expected
            checked[arm] = atom(models[arm], slots[arm], a.input/arm, ref['pin'], expected, masks)
            compared[arm] = compare_old(root/arm, cold['results'][arm]['report'],
                                        a.input/arm, index, expected['native'])
        phases['original_forward'] = time.perf_counter()-tick; tick = time.perf_counter()
        controls = {}
        def refused(name, call, code):
            try: call()
            except ValueError as e:
                need(str(e) == code, 'UTF8_FREE_COLD_CONTROL_CODE'); controls[name] = str(e)
            else: raise ValueError('MNLM_UTF8_FREE_COLD_CONTROL_ACCEPTED_'+name)
        def check(root, pin):
            return atom(models['parent'], slots['parent'], root, pin, expected_requests['parent'], masks)
        refused('wrong_pin', lambda:check(a.input/'parent', '0'*64), 'MNLM_TEXT_CORPUS_UTF8_FREE_COLD_PIN')
        for kind in ('byte','logit','completion'):
            dest = a.output/('tamper-'+kind); shutil.copytree(a.input/'parent', dest)
            report = json.loads((dest/'report.json').read_bytes())
            if kind == 'completion':
                report['atom_ended'] = False
                code = 'MNLM_TEXT_CORPUS_UTF8_FREE_COLD_SCOPE'
            else:
                filename = 'surface.bin' if kind == 'byte' else 'logits.bin'
                with (dest/filename).open('r+b') as f:
                    b = f.read(1); f.seek(0); f.write(bytes([b[0]^1]))
                report['files'][filename] = file_sha(dest/filename)
                code = 'MNLM_TEXT_CORPUS_UTF8_FREE_COLD_BYTE'
                if kind == 'logit':
                    # Rebind the envelopes too: refusal must come from the real
                    # uncached model, not just a stale checksum around corruption.
                    events = [json.loads(line) for line in (dest/'events.jsonl').read_text().splitlines()]
                    with (dest/'logits.bin').open('rb') as f:
                        events[0]['logits']['sha256'] = digest(f.read(1032))
                    chain = report['files']['request.json']
                    with (dest/'events.jsonl').open('wb') as f:
                        for event in events:
                            event.pop('chain'); event['previous'] = chain
                            chain = digest(canonical(event)); event['chain'] = chain
                            f.write(canonical(event)+b'\n')
                    report['chain'] = chain
                    report['files']['events.jsonl'] = file_sha(dest/'events.jsonl')
                    code = 'MNLM_TEXT_CORPUS_UTF8_FREE_COLD_LOGITS'
            (dest/'report.json').write_bytes(canonical(report))
            refused(kind, lambda:check(dest, file_sha(dest/'report.json')), code)
        forbidden = producer.previous.paired.P/'answer-native-plan-v1-20261023/report.json'
        refused('private_reference', lambda:forbidden.read_bytes(), 'MNLM_TEXT_CORPUS_FREE_TASK_PRIVATE_OPEN')
        parent.fresh(); correction.fresh()
        need({n:fingerprint(model.state_dict()) for n,model in models.items()} == pins and
             file_sha(a.input/'report.json') == a.pin, 'UTF8_FREE_COLD_AFTER')
        need(not torch.cuda.is_initialized(), 'UTF8_FREE_COLD_CPU_ONLY')
        phases['controls_seal'] = time.perf_counter()-tick; seconds = time.perf_counter()-began
        need(.9 <= sum(phases.values())/seconds <= 1.001, 'UTF8_FREE_COLD_PHASES')
        result = dict(complete=True, acceptance='author-checked', producer_pin=a.pin, checked=checked,
            compared=compared, controls=controls, all_new_logits_exact=True,
            all_new_bytes_exact=True, terminals_recounted=True, private_reference_refused=True,
            opened_zfs_paths=sorted(opened), weights_unchanged=True, gpu_used=False,
            semantic_validity_established=False, answer_ended=False, phases=phases, seconds=seconds,
            code=file_sha(Path(__file__)))
        pin = write(a.output/'report.json', result)
        print(json.dumps(dict(complete=True, pin=pin, seconds=seconds, checked=checked, compared=compared)), flush=True)
    finally:
        correction.close(); parent.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('input','output'):p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--pin', required=True)
    a = p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    try:run(a)
    except BaseException as e:
        if a.output.exists():write(a.output/'failure.json', dict(error=repr(e)))
        raise
