"""Supplemental window-count evaluation, with full denominators and source order.

Selection uses native shape and source addresses, never model scores. This cohort
is deliberately stratified; it does not estimate natural-frequency performance.
Native windows within an atom are not the atoms of a complete answer.
"""
import hashlib
from collections import defaultdict

import numpy as np

from text.constellation_corpus import need

POLICY = 'all-nontrain-multiwindow-plus-unique-same-document-single-v1'


def checked_counts(values, roster):
    need(len(values) == len(roster), 'WINDOW_EVAL_ROSTER')
    need(all(type(v) is int and 1 <= v <= 255 for v in values), 'WINDOW_EVAL_COUNTS')


def context_bounds(start, target, stop):
    need(type(start) is type(target) is type(stop) is int and start < target < stop,
         'WINDOW_EVAL_CONTEXT_BOUNDARY')
    return [start, target]


def select(memberships, documents, mapping, counts, codes, sides, components,
           metadata, train, original_evaluation, roster):
    """Return labels separately from complete, target-exclusive context addresses."""
    rare = sorted((m['document'], m['occurrence'], r['uid'], r['windows'])
                  for r in memberships for m in r['memberships'] if not m['train'])
    need(len({p for _, p, _, _ in rare}) == len(rare), 'WINDOW_EVAL_DUPLICATE_TARGET')
    used = defaultdict(set); rows = []; contexts = {}; missing = []; singles = {}
    for document, target, uid, expected in rare:
        start, stop = map(int, documents[document])
        need(document not in train and document not in original_evaluation
             and int(sides[document]) in (1, 2), 'WINDOW_EVAL_TRAIN_OR_OLD_EVAL')
        need(int(mapping[target]) == uid and counts[uid].tolist() == expected
             and max(expected) > 1, 'WINDOW_EVAL_NATIVE_TARGET')
        context_bounds(start, target, stop)
        if document not in contexts:
            contexts[document] = dict(document=document, start=start, document_stop=stop,
                                      stop=target, selected_targets=[])
            singles[document] = (np.flatnonzero(np.all(counts[mapping[start+1:stop]] == 1, axis=1))
                                  + start+1).tolist()
        context = contexts[document]
        candidates = [p for p in singles[document] if p not in used[document]]
        control = min(candidates, key=lambda p: hashlib.sha256(
            f'{POLICY}:{document}:{target}:{p}'.encode()).digest()) if candidates else None
        if control is not None:
            used[document].add(control)
        else:
            missing.append(dict(document=document, paired_target=target,
                                code='NO_UNUSED_SINGLE_WINDOW_CONTROL'))
        for stratum, position in [('multiwindow', target), ('singlewindow_control', control)]:
            if position is None:
                continue
            context_bounds(start, position, stop)
            key = str(position); source_uid = int(mapping[position])
            values = counts[source_uid].tolist(); current = counts[int(mapping[position-1])].tolist()
            checked_counts(values, roster); checked_counts(current, roster)
            rows.append(dict(key=key, document=document, case_component=int(components[document]),
                             source=metadata[document]['source_path'],
                             side=('train', 'development', 'query')[int(sides[document])],
                             stratum=stratum, paired_target=target, target_occurrence=position,
                             target_uid=source_uid, context=[start, position],
                             forecast_offset=position-start-1, target_counts=values,
                             target_codes=codes[source_uid].tolist(), copy_current=current))
            context['stop'] = max(context['stop'], position)
            context['selected_targets'].append(position)
    for document, context in contexts.items():
        context['uids'] = mapping[context['start']:context['stop']].tolist()
        context['selected_targets'] = sorted(context['selected_targets'])
        need(len(context['uids']) == context['stop']-context['start'], 'WINDOW_EVAL_PREFIX_COVERAGE')
    need(len({r['key'] for r in rows}) == len(rows), 'WINDOW_EVAL_DUPLICATE_ROW')
    return sorted(rows, key=lambda r: int(r['key'])), list(contexts.values()), missing


def score(rows, predictions, roster):
    """Missing/refused rows are failures in the original denominator, never dropped."""
    expected = {r['key'] for r in rows}
    need(set(predictions) <= expected, 'WINDOW_EVAL_UNKNOWN_PREDICTION')
    cells = {}
    for row in rows:
        target = row['target_counts']; checked_counts(target, roster)
        prediction = predictions.get(row['key'])
        if prediction is not None:
            checked_counts(prediction, roster)
        key = '|'.join((row['side'], row['source'], row['stratum']))
        if key not in cells:
            cells[key] = dict(rows=0, missing_or_refused=0, joint_correct=0,
                              per_instrument_correct={n: 0 for n in roster})
        cell = cells[key]; cell['rows'] += 1
        cell['missing_or_refused'] += int(prediction is None)
        cell['joint_correct'] += int(prediction == target)
        if prediction is not None:
            for i, name in enumerate(roster):
                cell['per_instrument_correct'][name] += int(prediction[i] == target[i])
    for cell in cells.values():
        cell['joint_accuracy'] = cell['joint_correct']/cell['rows']
        cell['per_instrument_accuracy'] = {n: v/cell['rows'] for n, v in cell['per_instrument_correct'].items()}
    return cells
