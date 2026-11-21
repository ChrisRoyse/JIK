"""Independent reconstruction and direct counts for known-zero local-donor controls."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.calyx_closure_readback import scan, bits
from audit.finance_local_null_readback import arrays, describe, read, same, sha

KINDS = ("mpnet_duplicate", "closure_duplicate", "finbert_reflection", "mpnet_double", "finbert_rotation")
KS = (5, 15, 30, "all")


def require(ok, code):
    if not ok:
        raise ValueError("MNLM_ZERO_CONTROL_READBACK_"+code)


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def reconstruct(kind, z):
    if kind == "mpnet_duplicate":
        return z[0]
    if kind == "closure_duplicate":
        return z[2]
    if kind == "finbert_reflection":
        return np.column_stack([-z[1][:, i] for i in range(23, -1, -1)])
    if kind == "mpnet_double":
        return z[0]+z[0]
    require(kind == "finbert_rotation", "KIND")
    columns = []
    for i in range(0, 24, 2):
        a, b = z[1][:, i], z[1][:, i+1]
        columns.extend((np.add(a, b)/np.sqrt(2.), np.subtract(b, a)/np.sqrt(2.)))
    return np.column_stack(columns)


def check_control(root, report_pin, z, y, donor_arrays, donor_pin, base_c, base_r):
    start = time.perf_counter()
    report = read(root/"report.json", report_pin)
    require(report["donor_source_sha256"] == donor_pin, "DONOR_BINDING")
    require(report["kind"] in KINDS and report["true_conditional_information_bits"] == 0. and
            report["known_truth"] == "candidate_is_function_of_conditioning", "KNOWN_TRUTH")
    for name, pin in report["files"].items():
        require(sha(root/name) == pin, "ARRAY_PIN")
    x = arrays(root/"candidate.npz")["candidate"]
    require(np.array_equal(x, reconstruct(report["kind"], z)), "CONTROL_TRANSFORM")
    saved = arrays(root/"counts.npz")
    n = len(y)
    idx = np.arange(n)
    require(report["n"] == n and n in (600, 1008), "POPULATION")
    base = bits(base_c)
    c, r = scan(z+[x], y, idx)
    require(np.array_equal(c, saved["observed_counts"]) and
            np.array_equal(r, saved["observed_radii"]), "OBSERVED_COUNTS")
    observed = bits(c)-base
    same(report["observed_signed_bits"], observed, "ZERO_CONTROL_OBSERVED")
    if report["kind"] in KINDS[:3]:
        require(np.array_equal(c, base_c) and np.array_equal(r, base_r) and observed == 0., "ISOMETRY_ZERO")
    require([(v["k"], v["draw"]) for v in report["rows"]] == [(k, d) for k in KS for d in range(19)], "DENOMINATOR")
    failed = []
    for ki, k in enumerate(KS):
        values = []
        for draw in range(19):
            key = f"{k}_{draw}"
            row = report["rows"][ki*19+draw]
            donor = donor_arrays["donors_"+key]
            require(donor.shape == (n,) and donor.dtype.kind in "iu" and
                    np.all((donor >= 0) & (donor < n)), "DONOR_INDEX")
            c, r = scan(z+[x[donor]], y, idx)
            if np.any(r <= 0):
                require(row["status"] == "refused" and row["code"] == "MNLM_LOCAL_NULL_DEGENERATE_RADIUS", "DRAW_REFUSAL")
            else:
                require(row["status"] == "measured" and np.array_equal(c, saved["counts_"+key]) and
                        np.array_equal(r, saved["radii_"+key]), "DRAW_COUNTS")
                value = bits(c)-base
                same(row["signed_bits"], value, "ZERO_CONTROL_DRAW_BITS")
                values.append(value)
        delta = observed-float(np.median(values)) if values else None
        expected = dict(draws=19, measured=len(values), refused=19-len(values),
            surrogate=describe(values) if values else None, observed_minus_median=delta,
            tail_fraction=sum(v >= observed for v in values)/len(values) if values else None,
            tail_denominator=len(values), p_value=None, conditional_null_certified=False)
        try:
            same(report["summaries"][str(k)], expected, "ZERO_CONTROL_SUMMARY")
        except ValueError as exc:
            raise ValueError("MNLM_ZERO_CONTROL_READBACK_SUMMARY") from exc
        if delta is not None and delta > .05:
            failed.append(str(k))
    require(failed == report["centering_failures"] and
            report["direct_estimator_exceeds_floor"] == (observed > .05), "VERDICT")
    require(.9 <= sum(report["timings"].values())/report["wall_seconds"] <= 1, "TIMINGS")
    return dict(kind=report["kind"], observed_signed_bits=observed, centering_failures=failed,
                direct_estimator_exceeds_floor=observed > .05, report_sha256=report_pin,
                surrogate_rows_recounted=76*n, wall_seconds=time.perf_counter()-start)


def run(a):
    start = time.perf_counter()
    a.output.mkdir(parents=True, exist_ok=False)
    write(a.output/"intent.json", dict(source=str(a.input), source_pin=a.pin))
    report = read(a.input/"report.json", a.pin)
    manifest = json.loads((a.input/"manifest.json").read_bytes())
    require(manifest["report_sha256"] == a.pin, "REPORT_MANIFEST")
    intent = read(a.input/"intent.json", manifest["intent_sha256"])
    require(intent["kinds"] == list(KINDS) and intent["neighbors"] == list(KS) and
            intent["draws"] == 19 and intent["decision_floor"] == .05, "PREDECLARED_DESIGN")
    require(report["complete"] and not report["scientific_admission"] and not report["conditional_null_certified"], "CLAIMS")
    for path, pin in report["source_bindings"].items():
        require(sha(path) == pin, "SOURCE_PIN")
    for path, pin in report["code_sha256"].items():
        require(sha(path) == pin, "CODE_PIN")
    old_root = Path(intent["source"])
    old = read(old_root/"report.json", intent["source_pin"])
    cold = read(intent["cold"], intent["cold_pin"])
    require(cold["complete"] and cold["producer_sha256"] == intent["source_pin"], "PRIOR_COLD")
    require([p["name"] for p in report["populations"]] == ["calibration", "confirmation"], "POPULATIONS")
    populations = []
    with threadpool_limits(limits=1):
        for pi, p in enumerate(report["populations"]):
            name = p["name"]
            parent = read(a.input/name/"report.json", p["report_sha256"])
            require([c["kind"] for c in parent["controls"]] == list(KINDS), "CONTROLS")
            source = read(old_root/name/"report.json", old["cases"][pi]["report_sha256"])
            require(source["name"] == name, "POPULATION_NAME")
            for filename, pin in source["files"].items():
                require(sha(old_root/name/filename) == pin and report["source_bindings"][str(old_root/name/filename)] == pin,
                        "POPULATION_FILES")
            with np.load(old_root/name/"inputs.npz", allow_pickle=False) as data:
                z, y = [data[f"block_{i}"] for i in range(3)], data["labels"]
            with np.load(old_root/name/"draws.npz", allow_pickle=False) as data:
                donors = {key:data[key] for key in data.files if key.startswith(("donors_", "base_"))}
            base_c, base_r = scan(z, y, np.arange(len(y)))
            require(np.array_equal(base_c, donors["base_counts"]) and
                    np.array_equal(base_r, donors["base_radii"]), "BASE_RECOUNT")
            same(parent["base_raw_bits"], bits(base_c), "ZERO_CONTROL_BASE")
            cases = [check_control(a.input/name/c["kind"], c["report_sha256"], z, y, donors,
                        source["files"]["draws.npz"], base_c, base_r) for c in parent["controls"]]
            for summary, actual in zip(parent["controls"], cases):
                for key in ("kind", "observed_signed_bits", "centering_failures", "direct_estimator_exceeds_floor"):
                    same(summary[key], actual[key], "ZERO_CONTROL_PARENT")
            population = dict(name=name, n=len(y), cases=cases)
            write(a.output/(name+".json"), population)
            populations.append(population)
    failure_cells = sum(len(c["centering_failures"]) for p in populations for c in p["cases"])
    require(failure_cells == report["centering_failure_cells"] and report["known_zero_cases"] == 10 and
            report["surrogate_draws"] == 760, "TOTAL_DENOMINATOR")
    expected = "SURROGATE_CENTERING_UNUSABLE_ON_THIS_POPULATION" if failure_cells else "NO_VIOLATION_IN_THESE_CONTROLS"
    require(report["verdict"] == expected and .9 <= report["timing_coverage"] <= 1, "FINAL_VERDICT")
    require(all(sha(p) == pin for p, pin in report["source_bindings"].items()), "SOURCE_AFTER")
    result = dict(complete=True, acceptance="author-checked", independently_adjudicated=False,
        scientific_admission=False, conditional_null_certified=False, producer_sha256=a.pin,
        populations=populations, centering_failure_cells=failure_cells, verdict=expected,
        boundaries=["deterministic_control_from_real_conditioning", "bound_donors_to_direct_counts", "signed_bits_and_known_zero_verdict"],
        wall_seconds=time.perf_counter()-start, code_sha256=sha(__file__))
    write(a.output/"report.json", result)
    print(json.dumps(dict(report_sha256=sha(a.output/"report.json"), failures=failure_cells,
                         verdict=expected, wall_seconds=result["wall_seconds"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
