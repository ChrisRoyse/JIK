"""Fixed finance local-permutation diagnostic (#12); no training or admission."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from text.local_permutation import (DRAWS, NEIGHBORS, SEED, counts, distance, distribution,
    donor_stats, donors, neighborhoods, require, sha, summarize, validate_donors, write)
from text.calyx_bits import raw_bits
from audit.calyx_closure_readback import standardize

NAMES = ("all-mpnet-base-v2", "finbert-mean", "specter2-base")
ROOT_PINS = ("d1a4b4e27761b94ba7603f87b23aa99f057b0d393dfc8e8200e4c2132ee5e12f",
             "e1bb2b7a8421bc5a7a2d987b384111c567fb74210501a47bc5c14dcdf7df6ed0")


def load_sources(path, pin):
    require(sha(path) == pin, "SOURCE_MANIFEST_PIN")
    spec = json.loads(path.read_bytes())
    entries = spec["sources"]
    require(len(entries) == 8, "SOURCE_CARDINALITY")
    for item in entries:
        require(sha(item["path"]) == item["sha256"] and
                Path(item["path"]).stat().st_size == item["bytes"], "SOURCE_PIN")
    paths = [Path(e["path"]) for e in entries]
    old, fit, new, replication = [json.loads(paths[i].read_bytes()) for i in (0, 1, 5, 6)]
    require(tuple(entries[i]["sha256"] for i in (0, 5)) == ROOT_PINS, "ROOT_PINS")
    selected = [r for r in fit["rows"] if r["source"]["candidate"] == NAMES[-1] and
                r["source"]["conditioning"] == list(NAMES[:-1]) and r["seed"] == 7 and
                Path(r["source"]["fixed_profile"]).name == "P159.npz"]
    require(len(selected) == 1 and selected[0] == spec["selected"], "FIXED_CASE")
    r = selected[0]
    require(old["reports"]["closure-v1/report.json"] == entries[1]["sha256"] and
            r["model_sha256"] == entries[2]["sha256"] and
            r["array_sha256"] == entries[3]["sha256"] and
            r["source"]["sha256"] == entries[4]["sha256"] and
            new["replication_report_sha256"] == entries[6]["sha256"] and
            replication["files"][paths[7].name] == entries[7]["sha256"] and
            replication["frozen_model_sha256"] == entries[2]["sha256"] and
            replication["frozen_landmark_profile_sha256"] == entries[4]["sha256"], "SOURCE_CHAIN")
    arrays = []
    for i in (3, 4, 7):
        with np.load(paths[i], allow_pickle=False) as source:
            arrays.append({k: source[k] for k in source.files})
    closure, profile, confirm = arrays
    design, evaluation = profile["design"], profile["evaluation"]
    require(len(design) == 504 and len(evaluation) == 1008 and len(confirm["labels"]) == 600,
            "POPULATION_SIZE")
    require(np.array_equal(closure["candidate"], profile[NAMES[-1]+"__profile"]) and
            np.array_equal(closure["labels"], profile["labels"]) and all(
                np.array_equal(closure[f"block_{i}"], profile[name+"__profile"])
                for i, name in enumerate(NAMES[:-1])), "CLOSURE_SOURCE")
    require(np.array_equal(closure["evaluation"], evaluation) and
            np.array_equal(closure["design"], design), "CLOSURE_SPLIT")
    xd = profile[NAMES[-1]+"__profile"][design]
    result = []
    for name, data, prediction_key, selected_rows in (
            ("calibration", profile, "predictions", evaluation),
            ("confirmation", confirm, "prediction", np.arange(600))):
        pred = closure["predictions"] if name == "calibration" else confirm[prediction_key]
        x = standardize(xd, data[NAMES[-1]+"__profile"][selected_rows])
        z = [standardize(profile[lens+"__profile"][design], data[lens+"__profile"][selected_rows])
             for lens in NAMES[:-1]] + [standardize(xd, pred)]
        require(x.shape == (len(selected_rows), 24) and all(b.shape == x.shape for b in z), "SLOT_SHAPE")
        result.append((name, x, z, data["labels"][selected_rows]))
    return spec, result


def assay(output, name, pop_index, x, z, y):
    start = time.perf_counter()
    root = output/name
    root.mkdir()
    np.savez(root/"inputs.npz", candidate=x, labels=y, **{f"block_{i}": b for i, b in enumerate(z)})
    dz, dx = distance(z), distance([x])
    base_counts, base_radii = counts(dz, y)
    base = raw_bits(dz, y)
    joint = np.maximum(dz, dx)
    observed_counts, observed_radii = counts(joint, y)
    observed = raw_bits(joint, y)-base
    geometry_seconds = time.perf_counter()-start
    control_start = time.perf_counter()
    duplicate = np.maximum(joint, dx)
    require(np.array_equal(duplicate, joint) and raw_bits(duplicate, y)-raw_bits(joint, y) == 0,
            "DUPLICATE_GAIN")
    reversed_gain = raw_bits(joint[::-1, ::-1], y[::-1])-raw_bits(dz[::-1, ::-1], y[::-1])
    renamed_gain = raw_bits(joint, -y-1)-raw_bits(dz, -y-1)
    require(abs(reversed_gain-observed) <= 1e-12 and abs(renamed_gain-observed) <= 1e-12,
            "ORDER_LABEL_INVARIANCE")
    identity_radius, identity_members = neighborhoods(dz, 1)
    identity = donors(identity_members, pop_index, 4, 0)
    unique = all(len(m) == 1 for m in identity_members)
    if unique:
        require(np.array_equal(identity, np.arange(len(y))), "IDENTITY_CONTROL")
    controls = dict(duplicate_gain=0., reversed_gain=reversed_gain, renamed_gain=renamed_gain,
                    unique_conditioning_states=unique, identity_self_donors=int(np.sum(identity == np.arange(len(y)))))
    control_seconds = time.perf_counter()-control_start
    rows = []
    arrays = dict(base_counts=base_counts, base_radii=base_radii, observed_counts=observed_counts,
                  observed_radii=observed_radii, identity=identity, identity_radius=identity_radius)
    null_start = time.perf_counter()
    for k_index, k in enumerate(NEIGHBORS):
        radius, members = neighborhoods(dz, k)
        arrays[f"radius_{k}"] = radius
        arrays[f"width_{k}"] = np.array([len(m) for m in members])
        for draw in range(DRAWS):
            mapping = donors(members, pop_index, k_index, draw)
            validate_donors(mapping, dz, radius)
            if k == "all":
                require(len(np.unique(mapping)) == len(y), "GLOBAL_NOT_BIJECTIVE")
            key = f"{k}_{draw}"
            arrays["donors_"+key] = mapping
            row = dict(k=k, draw=draw, diagnostics=donor_stats(mapping, dz, x))
            try:
                joint = np.maximum(dz, dx[np.ix_(mapping, mapping)])
                c, r = counts(joint, y)
                arrays["counts_"+key], arrays["radii_"+key] = c, r
                row.update(status="measured", signed_bits=raw_bits(joint, y)-base)
            except ValueError as exc:
                if str(exc) != "MNLM_LOCAL_NULL_DEGENERATE_RADIUS":
                    raise
                row.update(status="refused", code=str(exc), signed_bits=None)
            rows.append(row)
    null_seconds = time.perf_counter()-null_start
    persist_start = time.perf_counter()
    np.savez(root/"draws.npz", **arrays)
    result = dict(name=name, n=len(y), slots=[24, 24, 24], candidate_dimensions=24,
                  base_raw_bits=base, observed_signed_bits=observed, controls=controls,
                  zero_distance_multiplicity=distribution(np.sum(dz == 0, axis=1)),
                  rows=rows, summaries={str(k):dict(neighborhood_width=distribution(arrays[f"width_{k}"]),
                    **summarize([r for r in rows if r["k"] == k], observed)) for k in NEIGHBORS},
                  files={p.name:sha(p) for p in sorted(root.iterdir())},
                  timings=dict(geometry_seconds=geometry_seconds, control_seconds=control_seconds,
                               null_seconds=null_seconds))
    result["timings"]["persist_seconds"] = time.perf_counter()-persist_start
    result["wall_seconds"] = time.perf_counter()-start
    write(root/"report.json", result)
    return result


def run(a):
    start, cpu_start = time.perf_counter(), time.process_time()
    a.output.mkdir(parents=True, exist_ok=False)
    write(a.output/"intent.json", dict(source_manifest=str(a.sources), source_manifest_sha256=a.pin,
        seed=SEED, neighbors=list(NEIGHBORS), draws=DRAWS, scientific_admission=False,
        pid=os.getpid(), cpu_threads=1, gpu_used=False, estimator="signed_Calyx_raw_joint_minus_base_k3"))
    with threadpool_limits(limits=1):
        source_start = time.perf_counter()
        spec, inputs = load_sources(a.sources, a.pin)
        write(a.output/"sources.json", spec)
        source_seconds = time.perf_counter()-source_start
        rows = [assay(a.output, name, i, x, z, y) for i, (name, x, z, y) in enumerate(inputs)]
        after_start = time.perf_counter()
        for item in spec["sources"]:
            require(sha(item["path"]) == item["sha256"], "SOURCE_AFTER")
        code = [Path(__file__), Path(__file__).parents[1]/"text/local_permutation.py",
                Path(__file__).parents[1]/"text/calyx_bits.py",
                Path(__file__).parent/"calyx_closure_readback.py"]
        result = dict(complete=True, acceptance="author-checked", scientific_admission=False,
            conditional_information_certified=False, conditional_null_certified=False, p_value=None,
            served=False, source_manifest_sha256=a.pin,
            cases=[dict(name=r["name"], report_sha256=sha(a.output/r["name"]/"report.json")) for r in rows],
            code_sha256={str(p):sha(p) for p in code}, source_seconds=source_seconds,
            limitations=["Local proximity does not prove conditional exchangeability.",
                         "Donor reuse changes candidate marginal distribution; diagnostics report it.",
                         "Calibration was previously selected; confirmation already failed replication.",
                         "Signed MI difference is an estimator diagnostic, not a certified CMI bound."])
        result["after_seconds"] = time.perf_counter()-after_start
        result["wall_seconds"] = time.perf_counter()-start
        result["cpu_seconds"] = time.process_time()-cpu_start
        result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        result["timing_coverage"] = (source_seconds+result["after_seconds"]+
                                     sum(r["wall_seconds"] for r in rows))/result["wall_seconds"]
        require(.90 <= result["timing_coverage"] <= 1, "TIMING_COVERAGE")
        write(a.output/"report.json", result)
        write(a.output/"manifest.json", dict(report_sha256=sha(a.output/"report.json"),
              intent_sha256=sha(a.output/"intent.json"), sources_sha256=sha(a.output/"sources.json")))
        print(json.dumps(dict(report_sha256=sha(a.output/"report.json"), wall_seconds=result["wall_seconds"],
              cases=[dict(name=r["name"], observed=r["observed_signed_bits"], summaries=r["summaries"]) for r in rows])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
