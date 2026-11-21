"""Known conditional-zero method controls on frozen real finance geometry (#12)."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from text.calyx_bits import raw_bits
from text.local_permutation import (NEIGHBORS, DRAWS, counts, distance, require,
                                    sha, summarize, write, validate_donors)

KINDS = ("mpnet_duplicate", "closure_duplicate", "finbert_reflection", "mpnet_double", "finbert_rotation")


def candidate(kind, blocks):
    if kind == "mpnet_duplicate":
        return blocks[0].copy()
    if kind == "closure_duplicate":
        return blocks[2].copy()
    if kind == "finbert_reflection":
        return -blocks[1][:, ::-1]
    if kind == "mpnet_double":
        return 2*blocks[0]
    require(kind == "finbert_rotation", "CONTROL_KIND")
    b = blocks[1]
    out = np.empty_like(b)
    out[:, ::2] = (b[:, ::2]+b[:, 1::2])/np.sqrt(2.)
    out[:, 1::2] = (b[:, 1::2]-b[:, ::2])/np.sqrt(2.)
    return out


def load_source(root, pin, cold, cold_pin):
    require(sha(root/"report.json") == pin and sha(cold) == cold_pin, "CONTROL_SOURCE_PIN")
    report = json.loads((root/"report.json").read_bytes())
    reader = json.loads(cold.read_bytes())
    require(report["complete"] and reader["complete"] and reader["producer_sha256"] == pin and
            not report["scientific_admission"] and not report["conditional_null_certified"], "CONTROL_SOURCE_STATE")
    require([r["name"] for r in report["cases"]] == ["calibration", "confirmation"], "CONTROL_POPULATIONS")
    return report


def run_control(root, kind, blocks, y, dz, base, old, donor_pin):
    start = time.perf_counter()
    out = root/kind
    out.mkdir()
    x = candidate(kind, blocks)
    require(x.shape == (len(y), 24) and np.isfinite(x).all(), "CONTROL_CANDIDATE")
    dx = distance([x])
    joint = np.maximum(dz, dx)
    observed_c, observed_r = counts(joint, y)
    observed = float(raw_bits(joint, y)-base)
    if kind in KINDS[:3]:
        require(np.array_equal(joint, dz) and observed == 0., "CONTROL_ISOMETRY")
    geometry_seconds = time.perf_counter()-start
    rows, saved = [], dict(observed_counts=observed_c, observed_radii=observed_r)
    tick = time.perf_counter()
    for k in NEIGHBORS:
        for draw in range(DRAWS):
            key = f"{k}_{draw}"
            mapping = old["donors_"+key]
            row = dict(k=k, draw=draw)
            try:
                joint = np.maximum(dz, dx[np.ix_(mapping, mapping)])
                c, r = counts(joint, y)
                saved["counts_"+key], saved["radii_"+key] = c, r
                row.update(status="measured", signed_bits=raw_bits(joint, y)-base)
            except ValueError as exc:
                if str(exc) != "MNLM_LOCAL_NULL_DEGENERATE_RADIUS":
                    raise
                row.update(status="refused", code=str(exc), signed_bits=None)
            rows.append(row)
    null_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    np.savez(out/"candidate.npz", candidate=x)
    np.savez(out/"counts.npz", **saved)
    summary = {str(k):summarize([r for r in rows if r["k"] == k], observed) for k in NEIGHBORS}
    result = dict(kind=kind, true_conditional_information_bits=0., known_truth="candidate_is_function_of_conditioning",
        donor_source_sha256=donor_pin, n=len(y), observed_signed_bits=observed,
        direct_estimator_exceeds_floor=observed > .05,
        centering_failures=[k for k, v in summary.items() if v["observed_minus_median"] is not None
                            and v["observed_minus_median"] > .05],
        rows=rows, summaries=summary, files={p.name:sha(p) for p in sorted(out.iterdir())},
        timings=dict(geometry_seconds=geometry_seconds, null_seconds=null_seconds))
    result["timings"]["persist_seconds"] = time.perf_counter()-tick
    result["wall_seconds"] = time.perf_counter()-start
    require(.9 <= sum(result["timings"].values())/result["wall_seconds"] <= 1, "CONTROL_TIMING")
    write(out/"report.json", result)
    return result


def run(a):
    started, cpu_start = time.perf_counter(), time.process_time()
    a.output.mkdir(parents=True, exist_ok=False)
    write(a.output/"intent.json", dict(source=str(a.input), source_pin=a.pin, cold=str(a.cold), cold_pin=a.cold_pin,
        kinds=list(KINDS), neighbors=list(NEIGHBORS), draws=DRAWS, cpu_threads=1, gpu_used=False,
        true_conditional_information_bits=0., decision_floor=.05, scientific_admission=False))
    with threadpool_limits(limits=1):
        tick = time.perf_counter()
        source = load_source(a.input, a.pin, a.cold, a.cold_pin)
        input_seconds = time.perf_counter()-tick
        populations = []
        bindings = {str(a.input/"report.json"):a.pin, str(a.cold):a.cold_pin}
        for source_row in source["cases"]:
            tick = time.perf_counter()
            name = source_row["name"]
            before = a.input/name
            require(sha(before/"report.json") == source_row["report_sha256"], "CONTROL_POPULATION_PIN")
            source_report = json.loads((before/"report.json").read_bytes())
            for filename, pin in source_report["files"].items():
                require(sha(before/filename) == pin, "CONTROL_ARRAY_PIN")
                bindings[str(before/filename)] = pin
            bindings[str(before/"report.json")] = source_row["report_sha256"]
            with np.load(before/"inputs.npz", allow_pickle=False) as data:
                y = data["labels"]
                blocks = [data[f"block_{i}"] for i in range(3)]
            with np.load(before/"draws.npz", allow_pickle=False) as data:
                old = {key:data[key] for key in data.files if key.startswith(("donors_", "radius_", "base_"))}
            require(len(y) == (1008 if name == "calibration" else 600), "CONTROL_POPULATION_SIZE")
            dz = distance(blocks)
            c, r = counts(dz, y)
            require(np.array_equal(c, old["base_counts"]) and np.array_equal(r, old["base_radii"]), "CONTROL_BASE_COUNTS")
            for k in NEIGHBORS:
                for draw in range(DRAWS):
                    validate_donors(old[f"donors_{k}_{draw}"], dz, old[f"radius_{k}"])
            base = float(raw_bits(dz, y))
            out = a.output/name
            out.mkdir()
            setup_seconds = time.perf_counter()-tick
            rows = [run_control(out, kind, blocks, y, dz, base, old, source_report["files"]["draws.npz"])
                    for kind in KINDS]
            population = dict(name=name, n=len(y), base_raw_bits=base, setup_seconds=setup_seconds,
                controls=[dict(kind=r["kind"], report_sha256=sha(out/r["kind"]/"report.json"),
                    observed_signed_bits=r["observed_signed_bits"], centering_failures=r["centering_failures"],
                    direct_estimator_exceeds_floor=r["direct_estimator_exceeds_floor"], wall_seconds=r["wall_seconds"])
                    for r in rows])
            write(out/"report.json", population)
            populations.append(population)
        tick = time.perf_counter()
        require(all(sha(p) == pin for p, pin in bindings.items()), "CONTROL_SOURCE_AFTER")
        failures = sum(len(c["centering_failures"]) for p in populations for c in p["controls"])
        code = [Path(__file__), Path(__file__).parents[1]/"text/local_permutation.py",
                Path(__file__).parents[1]/"text/calyx_bits.py"]
        report = dict(complete=True, acceptance="author-checked", scientific_admission=False,
            conditional_null_certified=False, known_zero_cases=10, surrogate_draws=760,
            centering_failure_cells=failures,
            verdict="SURROGATE_CENTERING_UNUSABLE_ON_THIS_POPULATION" if failures else "NO_VIOLATION_IN_THESE_CONTROLS",
            populations=[dict(name=p["name"], report_sha256=sha(a.output/p["name"]/"report.json")) for p in populations],
            source_bindings=bindings, code_sha256={str(p):sha(p) for p in code}, input_seconds=input_seconds,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            limitations=["Method controls only, not candidate senses.", "Passing finite controls would not certify conditional-null validity."])
        report["after_seconds"] = time.perf_counter()-tick
        report["wall_seconds"] = time.perf_counter()-started
        report["cpu_seconds"] = time.process_time()-cpu_start
        accounted = input_seconds+report["after_seconds"]+sum(p["setup_seconds"]+
                    sum(c["wall_seconds"] for c in p["controls"]) for p in populations)
        report["timing_coverage"] = accounted/report["wall_seconds"]
        require(.9 <= report["timing_coverage"] <= 1, "CONTROL_TOTAL_TIMING")
        write(a.output/"report.json", report)
        write(a.output/"manifest.json", dict(report_sha256=sha(a.output/"report.json"),
                                            intent_sha256=sha(a.output/"intent.json")))
        print(json.dumps(dict(report_sha256=sha(a.output/"report.json"), verdict=report["verdict"],
              failures=failures, wall_seconds=report["wall_seconds"], populations=populations)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--cold", type=Path, required=True)
    p.add_argument("--cold-pin", required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
