"""Causal forecasts for a frozen native-window evaluation population.

Only context readings reach the predictor. Scoring consumes labels separately.
This adapter uses the existing model arithmetic and never chooses a proposal
against a target. CUDA execution requires the caller's existing GPU lease.
"""
import math

import torch

from model.legal_window_evaluation import score as count_score
from model.legal_window_prefix_pack import WindowPrefixPack
from model.native_device_transport import transfer
from model.native_placement_efficient import stream_for
from model.native_placement_training import NativePlacementForecaster, _complete
from model.native_population_training import fingerprint
from text.constellation_corpus import need


def proposals(architecture, roster):
    need(architecture in ('shared', 'own_slot', 'whole_proposals'), 'WINDOW_FORECAST_ARCHITECTURE')
    return tuple(roster) if architecture == 'whole_proposals' else ('assembled',)


def batches(step, tile):
    """Addresses only; no future native frame is read while planning a tile."""
    need(type(tile) is int and 1 <= tile <= 128, 'WINDOW_FORECAST_TILE')
    start, stop, uids = step['start'], step['stop'], step['uids']
    need(type(start) is type(stop) is int and 0 <= start < stop
         and len(uids) == stop-start, 'WINDOW_FORECAST_STEP')
    return tuple((start+i, uids[i:i+tile]) for i in range(0, len(uids), tile))


def validate_record(row, roster, sizes, max_windows):
    need(set(row) == {'codes', 'logits', 'counts', 'count_logits'}, 'WINDOW_FORECAST_RECORD')
    need(len(row['codes']) == len(row['logits']) == len(sizes)
         and set(row['counts']) == set(row['count_logits']) == set(roster)
         and set(max_windows) == set(roster), 'WINDOW_FORECAST_ROSTER')
    need(all(type(row['counts'][n]) is int for n in roster), 'WINDOW_FORECAST_COUNTS')
    need(all(type(size) is int and size > 0 for size in (*sizes, *max_windows.values())),
         'WINDOW_FORECAST_ALPHABETS')
    pairs = [(row['codes'][i], row['logits'][i], size) for i, size in enumerate(sizes)]
    pairs += [(row['counts'][n]-1, row['count_logits'][n], max_windows[n]) for n in roster]
    for token, logits, size in pairs:
        need(type(token) is int and 0 <= token < size and len(logits) == size
             and all(type(x) in (int, float) and math.isfinite(x) for x in logits),
             'WINDOW_FORECAST_VALUES')
        need(token == max(range(size), key=logits.__getitem__), 'WINDOW_FORECAST_ARGMAX')
    return row


def record(forecast, roster, sizes, max_windows):
    """Retain raw autonomous logits as well as decisions; never teacher-force labels."""
    need(set(forecast) == {'codes', 'logits', 'counts', 'count_logits'}, 'WINDOW_FORECAST_OUTPUT')
    need(forecast['codes'].shape == (1, len(sizes))
         and forecast['codes'].dtype == torch.int64
         and len(forecast['logits']) == len(sizes)
         and set(forecast['counts']) == set(forecast['count_logits']) == set(roster),
         'WINDOW_FORECAST_OUTPUT_LAYOUT')
    need(all(x.shape == (1, size) for x, size in zip(forecast['logits'], sizes))
         and all(forecast['counts'][n].shape == (1,)
                 and forecast['counts'][n].dtype == torch.int64
                 and forecast['count_logits'][n].shape == (1, max_windows[n]) for n in roster),
         'WINDOW_FORECAST_OUTPUT_LAYOUT')
    value = dict(codes=forecast['codes'][0].detach().cpu().tolist(),
                 logits=[x[0].detach().cpu().tolist() for x in forecast['logits']],
                 counts={n: int(forecast['counts'][n][0]) for n in roster},
                 count_logits={n: forecast['count_logits'][n][0].detach().cpu().tolist() for n in roster})
    return validate_record(value, roster, sizes, max_windows)


@torch.no_grad()
def forecast(pack, model, *, model_state, tile=8):
    """Read complete pasts once, retaining separate proposal and query identities.

The caller authenticates the checkpoint/target binding and owns the GPU lease.
Memory-limit refusals retain every affected query in the denominator. Integrity,
device and arithmetic errors abort instead of becoming a successful refusal.
"""
    need(type(pack) is WindowPrefixPack and isinstance(model, NativePlacementForecaster),
         'WINDOW_FORECAST_IMPLEMENTATION')
    need(not model.training and next(model.parameters()).device.type == 'cuda',
         'WINDOW_FORECAST_CUDA_EVAL_REQUIRED')
    need(tuple(model.roster) == pack.roster and tuple(model.proposals) == proposals(model.architecture, pack.roster),
         'WINDOW_FORECAST_MODEL_ROSTER')
    need(fingerprint(model.state_dict()) == model_state, 'WINDOW_FORECAST_MODEL_STATE')
    need(type(tile) is int and 1 <= tile <= 128, 'WINDOW_FORECAST_TILE')
    device = next(model.parameters()).device
    result = {n: {} for n in model.proposals}; refusals = {}; traces = []; total = 0
    memory_codes = {'MNLM_CODATA_PREFIX_STREAM_CACHE_MEMORY', 'MNLM_CODATA_PREFIX_STREAM_CURRENT_MEMORY',
                    'MNLM_CODATA_PREFIX_STREAM_ATTENTION_MEMORY', 'MNLM_TEXT_CORPUS_PREFIX_PACK_MEMORY_TILE'}
    for document in sorted(pack.documents):
        stream = stream_for(model); state = None; cursor = 0; refusal = None
        for step in pack.steps(document):
            if refusal is not None:
                refusals[step['key']] = refusal
                continue
            need(cursor == step['start'], 'WINDOW_FORECAST_SKIPPED_PREFIX')
            try:
                for offset, uids in batches(step, tile):
                    arrays = pack.frames(uids)
                    frames = tuple({n: torch.from_numpy(f[n]) for n in pack.roster} for f in arrays)
                    native = transfer(frames, device)
                    hidden, state = stream.step(native, context='window-eval:'+str(document),
                        offset=offset, state=state, detach_history=True)
                    need(len(hidden) == len(uids) and _complete(state, offset+len(uids)),
                         'WINDOW_FORECAST_PREFIX_COVERAGE')
                    cursor += len(uids); total += len(uids)
                need(cursor == step['stop'] == pack.queries[step['key']]['forecast_offset']+1,
                     'WINDOW_FORECAST_QUERY_OFFSET')
                contexts = model.contexts(hidden[-1:])
                need(tuple(contexts) == tuple(model.proposals), 'WINDOW_FORECAST_PROPOSALS')
                for name, (head, context) in contexts.items():
                    result[name][step['key']] = record(head.forecast(context), pack.roster,
                                                      model.sizes, head.max_windows)
                traces.append(dict(key=step['key'], document=document, observed_atoms=cursor,
                                   target_occurrence=pack.queries[step['key']]['target_occurrence']))
            except ValueError as error:
                if str(error) not in memory_codes: raise
                refusal = str(error); refusals[step['key']] = refusal
            finally:
                # Do not retain a document's device buffers through the next document.
                arrays = frames = native = hidden = contexts = context = None
        del stream, state
    pack.fresh()
    need(fingerprint(model.state_dict()) == model_state, 'WINDOW_FORECAST_MODEL_CHANGED')
    for rows in result.values():
        need(set(rows).isdisjoint(refusals) and set(rows) | set(refusals) == set(pack.queries),
             'WINDOW_FORECAST_FULL_DENOMINATOR')
    return dict(architecture=model.architecture, model_state=model_state, pack_pin=pack.pin,
                proposals=result, refusals=refusals, boundaries=traces, observed_atoms=total,
                tile=tile, targets_in_inputs=False)


def score(rows, prediction, roster, sizes, max_windows):
    """Exact count/region decisions; absent/refused rows remain failures."""
    expected = {r['key'] for r in rows}; names = proposals(prediction['architecture'], roster)
    need(len(expected) == len(rows) and set(prediction['proposals']) == set(names),
         'WINDOW_FORECAST_SCORE_SCOPE')
    need(set(prediction['refusals']) <= expected, 'WINDOW_FORECAST_UNKNOWN_REFUSAL')
    result = {}
    for name in names:
        values = prediction['proposals'][name]
        need(set(values) <= expected and set(values).isdisjoint(prediction['refusals']),
             'WINDOW_FORECAST_UNKNOWN_OR_REFUSED')
        for value in values.values(): validate_record(value, roster, sizes, max_windows)
        cells = count_score(rows, {k: [v['counts'][n] for n in roster] for k, v in values.items()}, roster)
        for cell in cells.values():
            cell.update(region_exact_correct=0, region_level_correct=[0]*len(sizes))
        for row in rows:
            codes = row['target_codes']
            need(len(codes) == len(sizes) and all(type(v) is int and 0 <= v < s for v, s in zip(codes, sizes)),
                 'WINDOW_FORECAST_TARGET_CODE')
            if row['key'] not in values: continue
            got = values[row['key']]['codes']; cell = cells['|'.join((row['side'], row['source'], row['stratum']))]
            cell['region_exact_correct'] += int(got == codes)
            for i in range(len(sizes)): cell['region_level_correct'][i] += int(got[i] == codes[i])
        result[name] = cells
    return result
