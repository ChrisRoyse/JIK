"""The full-TRAIN snap pool: every distinct TRAIN answer sentence with one window per sense (#30 recall).

Written 2026-11-09 after checkable-head-to-head-v1 (#30 comment 6737276815) showed the MNLM's ceiling is the
pool: wide-snap-pool-v1 holds the answer atoms of 2,000 TRAIN documents (11.4% of reference sentences).
This pool applies the same membership rule (answer atoms, i.e. from min(2, n-1) on, whose every sense has
exactly one window) to all TRAIN documents, keeping each distinct sentence (uid) once: equal uid means
byte-identical text and the same frozen readings, so duplicates add no candidate. CPU only; TRAIN only;
no model is read.

Stage vectors (output A):
  uids.npy     int64 [N]       pool row -> uid, sorted by (code level 1, 2, 3, uid): every code prefix is
                               one contiguous row range.
  codes.npy    uint8 [N, 3]    frozen region code of each row (the code cache's, authenticated).
  x-<i>.npy    float32 [N,768] sense i's single window, read from the certified native bank shard by shard.
  Gates: census; codes equal to the cache; every row finite and unit-norm; each of wide-snap-pool-v1's
  135,469 atoms (uid from checkable-cohort-v1) has bit-identical vectors and code here.
Stage index (output B, reads A by pin): a certified lower bound for the exact snap distance, GPU-resident.
  q8-<i>.npy    int8 [N,768]    round(x / s), s = max|x| / 127 per row.   scale-<i>.npy float32 [N]  s.
  qerr-<i>.npy  float64 [N]     e = ||x - s q8|| (exact, float64).
  For any query q: ||x-q|| >= ||s q8 - q|| - e (triangle inequality), so ||x-q||^2 >= max(0, ||s q8 - q|| - e)^2.
  Gate: on 20,000 seeded row pairs the bound never exceeds the exact float64 distance by more than the
  declared slack (model/wide_answer_trace.FullSnapPool). (The first index of 2026-11-09, a rank-128
  projection bound, left 31% of candidates to exact evaluation on real queries: full-snap-pool-check-v1.)
  pool.json    manifest of every file of A and B with sha256; its sha256 is the pool pin.
Stage residual (output C, reads B by pin): a second, host-RAM bound for the candidates the first leaves.
  r8-<i>.npy    int8 [N,768]   round(r / s2), r = x - s q8, s2 = max|r| / 127.   scale2-<i>.npy float32 [N]  s2.
  qerr2-<i>.npy float64 [N]    e2 = ||x - (s q8 + s2 r8)|| (exact).  ||x-q|| >= ||s q8 + s2 r8 - q|| - e2.
  pool.json (kind int8x2) lists A, B and C; its sha256 is the pool pin. The int8-only pool of B left on real
  queries ~244 rows per snap to be read from disk at random, where the host page cache is ~1 GB (the ZFS ARC
  holds the rest): 0.15-0.4 s per atom (recall-1 smoke, 2026-11-09).
Stage relocate (output D, reads C by pin): a byte-identical working copy of A's exact vectors on NVMe (--hot).
  /zfs/archive/mnlm is the HDD mirror (1 MiB records): each random 3 KiB row read costs a 1 MiB HDD read
  (~30 ms mean, ~100 ms p99 measured). pool.json (kind int8x2) points vectors at the copy; every copied file's
  sha256 equals A's, so the pool's members and values are unchanged; B and C stay where they are.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'full-snap-pool-v1'
ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
OLD = (ROOT/'wide-snap-pool-v1-20261104', '942f5a77d2bb53eb0ca327b748c2ebf70008d40ec500a6d69c47a72d1229f907')
CHECKABLE = (Path('/zfs/archive/mnlm/evidence/fsv/30/checkable-cohort-v1-20261109'),
             '4914843886aef27149799b2b8b2997d69f6c8e1799b0ded28e192b1f93148be3')
SHARD = 16384
CHUNK = 1 << 18


def shas(paths):
    with ThreadPoolExecutor(8) as ex: return dict(zip([p.name for p in paths], ex.map(file_sha, paths)))


def vectors(a):
    from audit.legal_complete_answer_consumer import prepare
    from model.legal_complete_answer_plan import Source
    import torch
    source = Source(ROOT); corpus, *_ = prepare(ROOT); cache, reader = corpus.cache, corpus.reader
    need(corpus.data.native.pin == source.binding['native_bank'], 'FULL_POOL_BANK'); roster = tuple(cache.roster)
    sides = np.asarray(source.sides); docs = np.asarray(source.documents); counts = np.asarray(source.counts)
    train = np.flatnonzero(sides == 0); parts = []
    for d in train:
        lo, hi = map(int, docs[d]); parts.append(np.asarray(source.mapping[lo+min(2, hi-lo-1):hi]))
    atoms = np.concatenate(parts).astype(np.int64); one = (counts[atoms] == 1).all(1)
    uids = np.unique(atoms[one]); N = len(uids)
    codes = np.concatenate([cache.take(uids[k:k+128].tolist())[0].numpy() for k in range(0, N, 128)]).astype(np.uint8)
    order = np.lexsort((uids, codes[:, 2], codes[:, 1], codes[:, 0])); uids, codes = uids[order], codes[order]
    census = dict(documents=int(len(train)), answer_atoms=int(len(atoms)), dropped_multiwindow=int((~one).sum()), atoms=int(N))
    np.save(a.output/'uids.npy', uids); np.save(a.output/'codes.npy', codes)
    row = np.empty(int(uids.max())+1, dtype=np.int64); row[uids] = np.arange(N)
    by_uid = np.sort(uids); starts = by_uid//SHARD*SHARD; t = time.perf_counter(); stats = {}
    for i, name in enumerate(roster):
        out = np.empty((N, 768), dtype=np.float32)  # rows land scattered: fill in RAM, write once sequentially
        for start in np.unique(starts):
            us = by_uid[starts == start]; d = reader.descriptor(name, int(start)); off = d['offsets']
            lo, hi = off[us-start], off[us-start+1]; need(bool(((hi-lo) == 1).all()), 'FULL_POOL_WINDOWS')
            v = np.load(d['root']/'vectors.npy', mmap_mode='r', allow_pickle=False)
            need(v.dtype == np.float32 and v.shape == (d['report']['windows'], 768), 'FULL_POOL_LAYOUT')
            block = np.array(v[lo], copy=True); v._mmap.close(); reader.data.native.descriptor_fresh(d)
            norm = np.linalg.norm(block.astype(np.float64), axis=1)
            need(bool(np.isfinite(block).all()) and bool((np.abs(norm-1) < 1e-4).all()), 'FULL_POOL_UNIT')
            out[row[us]] = block
        np.save(a.output/f'x-{i}.npy', out); del out; stats[name] = time.perf_counter()-t
        print(json.dumps(dict(sense=name, seconds=round(stats[name]))), flush=True)
    # cross-check against wide-snap-pool-v1, the pool every earlier cohort used
    need(file_sha(OLD[0]/'report.json') == OLD[1] and file_sha(CHECKABLE[0]/'report.json') == CHECKABLE[1], 'FULL_POOL_OLD_PIN')
    old_ref = json.loads((OLD[0]/'report.json').read_bytes())['pool']; need(file_sha(Path(old_ref['path'])) == old_ref['sha256'], 'FULL_POOL_OLD_FILE')
    ck = json.loads((CHECKABLE[0]/'report.json').read_bytes()); need(file_sha(CHECKABLE[0]/'pool-uids.npy') == ck['files']['pool-uids.npy'], 'FULL_POOL_OLD_UIDS')
    old = torch.load(old_ref['path'], map_location='cpu', weights_only=True); old_uids = np.load(CHECKABLE[0]/'pool-uids.npy')
    rows = row[old_uids]; need(np.array_equal(uids[rows], old_uids), 'FULL_POOL_OLD_MEMBERSHIP')
    need(np.array_equal(codes[rows].astype(np.int64), old['codes'].numpy()), 'FULL_POOL_OLD_CODES')
    for i, name in enumerate(roster):
        x = np.load(a.output/f'x-{i}.npy', mmap_mode='r'); need(np.array_equal(x[np.sort(rows)], old['x'][name].numpy()[np.argsort(rows)]), 'FULL_POOL_OLD_VECTORS:'+name)
    names = ['uids.npy', 'codes.npy']+[f'x-{i}.npy' for i in range(len(roster))]
    report = dict(schema=SCHEMA, stage='vectors', complete=True, roster=list(roster), census=census, source=source.binding['sources'],
                  native_bank=source.binding['native_bank'], files=shas([a.output/n for n in names]),
                  gates=dict(codes_equal_cache=N, finite_unit_rows=N, old_pool_atoms_bit_identical=int(len(old_uids))),
                  old_pool=OLD[1], seconds=dict(senses=stats, total=time.perf_counter()-a.began), train_only=True,
                  model_read=False, acceptance='author-checked')
    source.close(); return report


def index(a):
    need(file_sha(a.vectors/'report.json') == a.vectors_pin, 'FULL_POOL_VECTORS_PIN'); v = json.loads((a.vectors/'report.json').read_bytes())
    need(v['complete'] and v['stage'] == 'vectors', 'FULL_POOL_VECTORS_STAGE')
    need(shas([a.vectors/n for n in v['files']]) == v['files'], 'FULL_POOL_VECTORS_FILES')
    roster = v['roster']; N = v['census']['atoms']; rng = np.random.default_rng(20261109)
    pairs = rng.integers(N, size=(20000, 2)); worst = 0.; t = time.perf_counter(); errors = {}
    for i, name in enumerate(roster):
        x = np.load(a.vectors/f'x-{i}.npy', mmap_mode='r'); need(x.shape == (N, 768), 'FULL_POOL_SHAPE')
        q8 = np.empty((N, 768), dtype=np.int8); scale = np.empty(N, dtype=np.float32); err = np.empty(N)
        for k in range(0, N, CHUNK):
            b = np.asarray(x[k:k+CHUNK]); s = (np.abs(b).max(1)/127).astype(np.float32); need(bool((s > 0).all()), 'FULL_POOL_ZERO_ROW')
            q = np.rint(b/s[:, None]); need(bool((np.abs(q) <= 127).all()), 'FULL_POOL_QUANT_RANGE')
            q8[k:k+CHUNK] = q; scale[k:k+CHUNK] = s
            err[k:k+CHUNK] = np.linalg.norm(b.astype(np.float64)-q.astype(np.float64)*s.astype(np.float64)[:, None], axis=1)
        np.save(a.output/f'q8-{i}.npy', q8); np.save(a.output/f'scale-{i}.npy', scale); np.save(a.output/f'qerr-{i}.npy', err)
        errors[name] = dict(mean=float(err.mean()), max=float(err.max()))
        xa, xb = np.asarray(x[pairs[:, 0]], np.float64), np.asarray(x[pairs[:, 1]], np.float64)
        exact = ((xa-xb)**2).sum(1); y = q8[pairs[:, 0]].astype(np.float64)*scale[pairs[:, 0]].astype(np.float64)[:, None]
        bound = np.maximum(np.linalg.norm(y-xb, axis=1)-err[pairs[:, 0]], 0)**2; slack = 1e-6*(1+np.linalg.norm(xb, axis=1))**2
        need(bool((bound <= exact+slack).all()), 'FULL_POOL_BOUND:'+name); worst = max(worst, float((bound-exact).max()))
        del q8; print(json.dumps(dict(sense=name, error=errors[name], seconds=round(time.perf_counter()-t))), flush=True)
    names = [f'{p}-{i}.npy' for p in ('q8', 'scale', 'qerr') for i in range(len(roster))]
    files = dict(shas([a.output/n for n in names]))
    manifest = dict(schema=SCHEMA, roster=roster, kind='int8', census=v['census'], vectors=dict(path=str(a.vectors), report=a.vectors_pin, files=v['files']),
                    index=dict(path=str(a.output), files=files), slack='1e-6*(1+||q||)^2 per sense, times its weight',
                    rule='nearest row in the deepest non-empty code prefix; exact float64 distance; ties -> lowest row')
    write_committed(a.output/'pool.json', manifest)
    return dict(schema=SCHEMA, stage='index', kind='int8', complete=True, vectors=a.vectors_pin, quantisation_error=errors,
                pool=dict(path=str(a.output/'pool.json'), sha256=file_sha(a.output/'pool.json')),
                gates=dict(bound_pairs_per_sense=len(pairs), worst_bound_minus_exact=worst), census=v['census'],
                seconds=time.perf_counter()-a.began, train_only=True, model_read=False, acceptance='author-checked')


def residual(a):
    need(file_sha(a.index/'report.json') == a.index_pin, 'FULL_POOL_INDEX_PIN'); ix = json.loads((a.index/'report.json').read_bytes())
    need(ix['complete'] and ix['stage'] == 'index' and ix.get('kind') == 'int8', 'FULL_POOL_INDEX_STAGE')
    m = json.loads(Path(ix['pool']['path']).read_bytes()); need(file_sha(Path(ix['pool']['path'])) == ix['pool']['sha256'], 'FULL_POOL_MANIFEST')
    V, I = Path(m['vectors']['path']), Path(m['index']['path'])
    need(shas([V/n for n in m['vectors']['files']]) == m['vectors']['files'] and shas([I/n for n in m['index']['files']]) == m['index']['files'], 'FULL_POOL_FILES')
    roster = m['roster']; N = m['census']['atoms']; rng = np.random.default_rng(20261109)
    pairs = rng.integers(N, size=(20000, 2)); worst = 0.; t = time.perf_counter(); errors = {}
    for i, name in enumerate(roster):
        x = np.load(V/f'x-{i}.npy', mmap_mode='r'); q8 = np.load(I/f'q8-{i}.npy', mmap_mode='r'); s1 = np.load(I/f'scale-{i}.npy')
        r8 = np.empty((N, 768), dtype=np.int8); s2 = np.empty(N, dtype=np.float32); e2 = np.empty(N)
        for k in range(0, N, CHUNK):
            b = np.asarray(x[k:k+CHUNK], np.float64); base = np.asarray(q8[k:k+CHUNK], np.float64)*s1[k:k+CHUNK].astype(np.float64)[:, None]
            r = b-base; mx = np.abs(r).max(1); sc = np.where(mx > 0, mx/127, 1.).astype(np.float32)
            q = np.rint(r/sc.astype(np.float64)[:, None]); need(bool((np.abs(q) <= 127).all()), 'FULL_POOL_RESIDUAL_RANGE')
            r8[k:k+CHUNK] = q; s2[k:k+CHUNK] = sc; e2[k:k+CHUNK] = np.linalg.norm(b-(base+q*sc.astype(np.float64)[:, None]), axis=1)
        np.save(a.output/f'r8-{i}.npy', r8); np.save(a.output/f'scale2-{i}.npy', s2); np.save(a.output/f'qerr2-{i}.npy', e2)
        errors[name] = dict(mean=float(e2.mean()), max=float(e2.max()))
        xa, xb = np.asarray(x[pairs[:, 0]], np.float64), np.asarray(x[pairs[:, 1]], np.float64); j = pairs[:, 0]
        y = np.asarray(q8[j], np.float64)*s1[j].astype(np.float64)[:, None]+r8[j].astype(np.float64)*s2[j].astype(np.float64)[:, None]
        bound = np.maximum(np.linalg.norm(y-xb, axis=1)-e2[j], 0)**2; exact = ((xa-xb)**2).sum(1); slack = 1e-6*(1+np.linalg.norm(xb, axis=1))**2
        need(bool((bound <= exact+slack).all()), 'FULL_POOL_BOUND2:'+name); worst = max(worst, float((bound-exact).max()))
        del r8; print(json.dumps(dict(sense=name, error2=errors[name], seconds=round(time.perf_counter()-t))), flush=True)
    names = [f'{p}-{i}.npy' for p in ('r8', 'scale2', 'qerr2') for i in range(len(roster))]
    manifest = dict(m, kind='int8x2', residual=dict(path=str(a.output), files=dict(shas([a.output/n for n in names]))))
    write_committed(a.output/'pool.json', manifest)
    return dict(schema=SCHEMA, stage='index', kind='int8x2', complete=True, vectors=m['vectors']['report'], index=a.index_pin,
                residual_error=errors, pool=dict(path=str(a.output/'pool.json'), sha256=file_sha(a.output/'pool.json')),
                gates=dict(bound2_pairs_per_sense=len(pairs), worst_bound2_minus_exact=worst), census=m['census'],
                seconds=time.perf_counter()-a.began, train_only=True, model_read=False, acceptance='author-checked')


def relocate(a):
    import shutil
    need(file_sha(a.index/'report.json') == a.index_pin, 'FULL_POOL_SOURCE_PIN'); src = json.loads((a.index/'report.json').read_bytes())
    need(src['complete'] and src.get('kind') == 'int8x2', 'FULL_POOL_SOURCE_KIND')
    m = json.loads(Path(src['pool']['path']).read_bytes()); need(file_sha(Path(src['pool']['path'])) == src['pool']['sha256'], 'FULL_POOL_MANIFEST')
    V = Path(m['vectors']['path']); need(not a.hot.exists(), 'FULL_POOL_HOT_EXISTS'); a.hot.mkdir(parents=True)
    for n in m['vectors']['files']: shutil.copyfile(V/n, a.hot/n)
    copied = shas([a.hot/n for n in m['vectors']['files']]); need(copied == m['vectors']['files'], 'FULL_POOL_COPY_SHA')
    manifest = dict(m, vectors=dict(m['vectors'], path=str(a.hot), archive=str(V)))
    write_committed(a.output/'pool.json', manifest)
    return dict(schema=SCHEMA, stage='index', kind='int8x2', complete=True, source=a.index_pin, vectors_copy=dict(path=str(a.hot), files=copied),
                pool=dict(path=str(a.output/'pool.json'), sha256=file_sha(a.output/'pool.json')), census=m['census'],
                seconds=time.perf_counter()-a.began, train_only=True, model_read=False, acceptance='author-checked')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=('vectors', 'index', 'residual', 'relocate'), required=True); p.add_argument('--hot', type=Path)
    p.add_argument('--index', type=Path); p.add_argument('--index-pin')
    p.add_argument('--vectors', type=Path); p.add_argument('--vectors-pin')
    p.add_argument('--cuda', action='store_true', help='appended by imported audit modules; ignored, CUDA is never used')
    a = p.parse_args(); need(not a.output.exists(), 'FULL_POOL_OUTPUT_EXISTS'); a.output.mkdir(parents=True); a.began = time.perf_counter()
    need((a.stage == 'index') == (a.vectors is not None and a.vectors_pin is not None)
         and (a.stage in ('residual', 'relocate')) == (a.index is not None and a.index_pin is not None)
         and (a.stage == 'relocate') == (a.hot is not None), 'FULL_POOL_ARGS')
    report = dict(vectors=vectors, index=index, residual=residual, relocate=relocate)[a.stage](a)
    report['code'] = file_sha(Path(__file__)); pin = write_committed(a.output/'report.json', report)
    print(json.dumps(dict(complete=True, report=pin, census=report['census'])), flush=True)


if __name__ == '__main__':
    main()
