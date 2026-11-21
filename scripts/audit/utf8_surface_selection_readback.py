"""Independent Python-codec oracle and cold recount of UTF-8 selection evidence."""
import argparse
import codecs
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
               str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit.utf8_surface_selection import source
from claims.process_conditions import write_committed as write
from model.free_answer_surface import rows
from model.utf8_surface_selection import Utf8Selection, transition
from text.constellation_corpus import canonical, file_sha, need

REPRESENTATIVES = (b'', b'\xc2', b'\xe1', b'\xf1', b'\xe0', b'\xed', b'\xf0', b'\xf4')


def decoder(prefix=b''):
    d = codecs.getincrementaldecoder('utf-8')('strict')
    d.decode(prefix, final=False)
    return d


def oracle(prefix, token):
    if token == 256:
        return False
    try:
        d = decoder(prefix)
        d.decode(b'' if token == 257 else bytes([token]), final=token == 257)
        if token == 257 or not d.getstate()[0]:
            return True
        # Python can buffer an already impossible prefix (e.g. ED A0) until
        # its final continuation. Require an actual strict-decodable completion.
        raw = prefix+bytes([token])
        for length in range(1, 4):
            for first in range(0x80, 0xc0):
                try:
                    (raw+bytes([first])+b'\x80'*(length-1)).decode('utf-8', 'strict')
                    return True
                except UnicodeDecodeError:
                    pass
        return False
    except UnicodeDecodeError:
        return False


def state(d):
    pending = d.getstate()[0]
    if not pending:
        return 0
    head = pending[0]
    if len(pending) == 1 and head in (0xe0, 0xed, 0xf0, 0xf4):
        return {0xe0:4, 0xed:5, 0xf0:6, 0xf4:7}[head]
    length = 2 if head < 0xe0 else (3 if head < 0xf0 else 4)
    return length-len(pending)


def grammar_check():
    masks = [[oracle(p, t) for t in range(258)] for p in REPRESENTATIVES]
    for s, p in enumerate(REPRESENTATIVES):
        need(state(decoder(p)) == s, 'UTF8_ORACLE_STATE')
        for t in range(258):
            after = transition(s, t)
            need((after >= 0) == masks[s][t], 'UTF8_GRAMMAR_MEMBERSHIP')
            if after >= 0:
                d = decoder(p)
                d.decode(b'' if t == 257 else bytes([t]), final=t == 257)
                need(after == state(d), 'UTF8_GRAMMAR_SUCCESSOR')
    scalars = total_bytes = 0
    for cp in range(0x110000):
        if 0xd800 <= cp <= 0xdfff:
            continue
        raw = chr(cp).encode('utf-8'); s = 0
        for t in raw:
            s = transition(s, t)
            need(s >= 0, 'UTF8_SCALAR_EXCLUDED')
        need(s == 0, 'UTF8_SCALAR_INCOMPLETE')
        scalars += 1; total_bytes += len(raw)
    return masks, dict(state_symbol_pairs=8*258, unicode_scalars=scalars, bytes=total_bytes)


def recount(root, report, masks, ledger):
    counts = dict(decisions=0, unchanged=0, changes=0, censored_decisions=0,
                  completed_atoms=0, attempted_atoms=0)
    changes = []
    with ledger.open() as saved:
        for arm in ('parent', 'corrected'):
            active = False
            for row, logits in rows(root/arm, report['results'][arm]['report']):
                if row['kind'] == 'atom_start':
                    d = decoder(); active = True; size = 0
                    counts['attempted_atoms'] += 1
                if logits is None:
                    continue
                counts['decisions'] += 1
                if not active:
                    counts['censored_decisions'] += 1
                    continue
                values = logits.tolist(); before = state(d)
                raw = max(range(258), key=values.__getitem__)
                token = max((i for i in range(258) if masks[before][i]), key=values.__getitem__)
                need(raw == row['token'], 'UTF8_COLD_RAW')
                d.decode(b'' if token == 257 else bytes([token]), final=token == 257)
                status = ('empty_refusal' if size == 0 else 'atom_eos') if token == 257 else 'byte'
                size += token != 257
                choice = dict(grammar='rfc3629-utf8-v1', raw_token=raw, token=token,
                              changed=raw != token, state_before=before, state_after=state(d),
                              status=status, bytes=size, semantic_validity_established=False)
                expected = dict(arm=arm, ordinal=row['ordinal'], atom=row['atom'],
                                position=row['position'], logits=row['logits'], choice=choice)
                line = saved.readline()
                need(line and json.loads(line) == expected, 'UTF8_COLD_DECISION')
                if raw != token:
                    changes.append(expected); counts['changes'] += 1; active = False
                else:
                    counts['unchanged'] += 1
                    counts['completed_atoms'] += status == 'atom_eos'
        need(saved.read() == '', 'UTF8_COLD_EXTRA')
    return counts, changes


def run(a):
    began = time.perf_counter(); torch.set_num_threads(1)
    a.output.mkdir(exist_ok=False)
    need(file_sha(a.input/'report.json') == a.pin, 'UTF8_COLD_PIN')
    r = json.loads((a.input/'report.json').read_bytes())
    need(r['source_pin'] == a.source_pin and r['complete'] and not r['post_change_rollout_tested']
         and not r['semantic_validity_established'] and not r['served'], 'UTF8_COLD_SCOPE')
    root, original = source(Path(r['source']), a.source_pin)
    need(original['source'] == r['trajectory'], 'UTF8_COLD_SOURCE')
    for name, pin in r['code'].items():
        need(file_sha(Path(__file__).parents[1]/name) == pin, 'UTF8_COLD_CODE')
    need(file_sha(a.input/'decisions.jsonl') == r['decisions_pin'], 'UTF8_COLD_LEDGER_PIN')
    tick = time.perf_counter(); masks, grammar = grammar_check()
    phases = dict(grammar=time.perf_counter()-tick)
    tick = time.perf_counter()
    counts, changes = recount(root, original, masks, a.input/'decisions.jsonl')
    need(counts == r['counts'] and changes == r['changes'], 'UTF8_COLD_SUMMARY')
    phases['recount'] = time.perf_counter()-tick
    tick = time.perf_counter(); controls = {}
    def refuses(name, fn, expected):
        try:
            fn()
        except ValueError as e:
            need(str(e) == expected, 'UTF8_CONTROL_CODE'); controls[name] = str(e)
        else:
            raise ValueError('MNLM_UTF8_CONTROL_ACCEPTED_'+name)
    tampered = a.output/'tampered-decisions.jsonl'
    with (a.input/'decisions.jsonl').open('rb') as src, tampered.open('xb') as dst:
        first = json.loads(src.readline()); first['choice']['token'] = 256
        dst.write(canonical(first)+b'\n')
        for block in iter(lambda: src.read(1 << 20), b''):
            dst.write(block)
    refuses('changed_decision', lambda: recount(root, original, masks, tampered),
            'MNLM_TEXT_CORPUS_UTF8_COLD_DECISION')
    refuses('wrong_source', lambda: source(Path(r['source']), '0'*64),
            'MNLM_TEXT_CORPUS_UTF8_SOURCE_PIN')
    selector = Utf8Selection('cpu')
    bad = torch.zeros(258, dtype=torch.float32); bad[0] = torch.nan
    refuses('nonfinite', lambda: selector.select(bad), 'MNLM_UTF8_SELECTION_NONFINITE')
    need(selector.state == 0 and selector.bytes == 0, 'UTF8_FAILED_MUTATION')
    scores = torch.zeros(258, dtype=torch.float32); scores[257] = 10
    need(selector.select(scores)['status'] == 'empty_refusal', 'UTF8_EMPTY_REFUSAL')
    refuses('reuse_closed', lambda: selector.select(scores), 'MNLM_UTF8_SELECTION_CLOSED')
    for prefix in REPRESENTATIVES[1:]:
        selector.reset()
        for b in prefix:
            scores.fill_(0); scores[b] = 10; selector.select(scores)
        scores.fill_(0); scores[257] = 10
        need(selector.select(scores)['status'] == 'byte', 'UTF8_PREMATURE_EOS')
    invalid = ('c080', 'eda080', 'f4908080', 'f5808080', '80', 'e08080', 'f0808080')
    for hexed in invalid:
        s = 0
        for b in bytes.fromhex(hexed):
            s = transition(s, b)
            if s < 0: break
        need(s < 0, 'UTF8_MALFORMED_ACCEPTED')
    phases['controls'] = time.perf_counter()-tick
    need(file_sha(a.input/'report.json') == a.pin and file_sha(a.input/'decisions.jsonl') ==
         r['decisions_pin'] and file_sha(Path(r['source'])) == a.source_pin, 'UTF8_AFTER_CHANGED')
    result = dict(complete=True, acceptance='author-checked', producer_pin=a.pin, counts=counts,
                  grammar=grammar, controls=controls, malformed_sequences=len(invalid),
                  premature_eos_states=7, empty_refusal_preserved=True, phases=phases,
                  seconds=time.perf_counter()-began, post_change_rollout_tested=False,
                  semantic_validity_established=False, sources_unchanged=True,
                  code=file_sha(Path(__file__)))
    pin = write(a.output/'report.json', result)
    print(json.dumps(dict(pin=pin, counts=counts, grammar=grammar, seconds=result['seconds'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--pin', required=True)
    p.add_argument('--source-pin', required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
