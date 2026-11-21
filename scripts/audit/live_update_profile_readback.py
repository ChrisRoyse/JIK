"""Recount an external, nonblocking live-worker profile without importing Torch."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re


def require(condition, code):
    if not condition:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def recount(raw):
    data = json.loads(raw)
    frames = data['shared']['frames']
    require(frames and data['profiles'], 'PROFILE_EMPTY')
    result = []
    for profile in data['profiles']:
        samples, weights = profile['samples'], profile['weights']
        require(profile['type'] == 'sampled' and profile['unit'] == 'seconds', 'PROFILE_FORMAT')
        require(samples and len(samples) == len(weights), 'PROFILE_SAMPLES')
        leaf, inclusive = Counter(), Counter()
        total = 0.0
        for stack, weight in zip(samples, weights):
            require(type(weight) in (int, float) and math.isfinite(weight) and weight > 0,
                    'PROFILE_WEIGHT')
            require(stack and all(type(i) is int and 0 <= i < len(frames) for i in stack),
                    'PROFILE_FRAME')
            names = ['{} ({}:{})'.format(frames[i]['name'], frames[i].get('file', ''),
                                       frames[i].get('line', '')) for i in stack]
            leaf[names[-1]] += weight
            for name in set(names):
                inclusive[name] += weight
            total += weight
        require(math.isclose(sum(leaf.values()), total, rel_tol=1e-12), 'PROFILE_ACCOUNTING')
        def ranked(counts):
            return [dict(frame=k, seconds=v, fraction=v/total) for k, v in counts.most_common(40)]
        result.append(dict(name=profile['name'], samples=len(samples), seconds=total,
                           leaf=ranked(leaf), inclusive=ranked(inclusive)))
    return result


def readback(root, expected):
    capture = (root/'capture.json').read_bytes()
    require(sha(capture) == expected, 'PROFILE_CAPTURE_PIN')
    receipt = json.loads(capture)
    require(receipt['schema'] == 'live-profile-capture-v1', 'PROFILE_CAPTURE_SCHEMA')
    files = receipt['files']
    required = {'report.json', 'stacks.json', 'before.json', 'after.json', 'profiler.log',
                'command.json', 'tool.json', 'negative-identity.json'}
    require(required <= set(files), 'PROFILE_CAPTURE_FILES')
    for name, pin in files.items():
        require(Path(name).name == name, 'PROFILE_CAPTURE_PATH')
        require(sha((root/name).read_bytes()) == pin, 'PROFILE_CAPTURE_CONTENT')
    raw = (root/'report.json').read_bytes()
    report = json.loads(raw)
    require(report['schema'] == 'live-nonblocking-profile-v1' and report['returncode'] == 0,
            'PROFILE_EXECUTION')
    command = json.loads((root/'command.json').read_bytes())
    require(command == report['command'] and '--nonblocking' in command, 'PROFILE_COMMAND')
    profile = (root/'stacks.json').read_bytes()
    require(sha(profile) == report['profile_sha256'] and len(profile) == report['bytes'],
            'PROFILE_PAYLOAD_PIN')
    before, after = [json.loads((root/n).read_bytes()) for n in ('before.json', 'after.json')]
    for key in ('pid', 'start', 'cmd_sha256', 'clock_ticks', 'page_bytes'):
        require(before['process'][key] == after['process'][key], 'PROFILE_PROCESS_CHANGED')
    require(before['source'] == after['source'] == report['source'], 'PROFILE_SOURCE_CHANGED')
    require(after['progress']['step'] > before['progress']['step'], 'PROFILE_NO_PROGRESS')
    require((report['before_step'], report['after_step']) ==
            (before['progress']['step'], after['progress']['step']), 'PROFILE_STEP_RECOUNT')
    counted = recount(profile)
    match = re.search(r'Samples: (\d+) Errors: (\d+)', (root/'profiler.log').read_text())
    require(match and int(match[1]) == sum(p['samples'] for p in counted), 'PROFILE_LOG_RECOUNT')
    require([(p['name'], p['samples']) for p in counted] ==
            [(p['name'], p['samples']) for p in report['profiles']], 'PROFILE_SAMPLE_RECOUNT')
    for a, b in zip(counted, report['profiles']):
        require(math.isclose(a['seconds'], b['weight'], rel_tol=1e-12), 'PROFILE_WEIGHT_RECOUNT')
    negative = []
    for label, alter in (
        ('empty', lambda d: d.update(profiles=[])),
        ('weight', lambda d: d['profiles'][0]['weights'].__setitem__(0, -1)),
        ('frame', lambda d: d['profiles'][0]['samples'][0].append(len(d['shared']['frames']))),
        ('missing_weight', lambda d: d['profiles'][0]['weights'].pop()),
    ):
        data = json.loads(profile); alter(data)
        try:
            recount(json.dumps(data).encode())
        except ValueError as e:
            negative.append(dict(name=label, refusal=str(e)))
        else:
            raise ValueError('PROFILE_NEGATIVE_ACCEPTED')
    cpu_ticks = sum(after['process'][k]-before['process'][k] for k in ('user_ticks', 'system_ticks'))
    return dict(schema='live-profile-readback-v1', capture_sha256=expected, report_sha256=sha(raw),
                profile_sha256=sha(profile), profiles=counted, negative_controls=negative,
                sampler_errors=int(match[2]),
                elapsed_observation=after['time']-before['time'],
                process_cpu_seconds=cpu_ticks/after['process']['clock_ticks'],
                completed_updates=after['progress']['step']-before['progress']['step'],
                rss_before=before['process']['rss_pages']*before['process']['page_bytes'],
                rss_after=after['process']['rss_pages']*after['process']['page_bytes'],
                scope='Author-checked active stack samples from one interval; no speedup or whole-run attribution.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = readback(args.root, args.pin)
    raw = (json.dumps(result, sort_keys=True, separators=(',', ':'))+'\n').encode()
    with args.output.open('xb') as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    require(args.output.read_bytes() == raw, 'PROFILE_READBACK_WRITE')
    print(json.dumps(dict(path=str(args.output), sha256=sha(raw),
                         completed_updates=result['completed_updates'],
                         profiles=[dict(name=p['name'], samples=p['samples'], leaf=p['leaf'][:10])
                                   for p in result['profiles']]), sort_keys=True))


if __name__ == '__main__':
    main()
