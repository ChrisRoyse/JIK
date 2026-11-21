"""Cold reader for #12 local-null artifacts; independent source/scaling/donor/count paths."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.calyx_closure_readback import distance, scan, bits, prediction


def require(ok, code):
    if not ok:
        raise ValueError("MNLM_LOCAL_NULL_READBACK_"+code)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, pin):
    require(sha(path) == pin, "FILE_PIN")
    return json.loads(Path(path).read_bytes())


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def describe(values):
    values = np.asarray(values)
    return dict(min=float(min(values)), median=float(np.median(values)),
                mean=float(np.mean(values)), max=float(max(values)))


def same(actual, expected, code):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), code)
        for key in expected:
            same(actual[key], expected[key], code)
    elif isinstance(expected, float):
        require(np.isfinite(actual) and abs(actual-expected) <= 1e-12, code)
    else:
        require(actual == expected, code)


def expected_sources(source):
    entries = source["sources"]
    for entry in entries:
        require(sha(entry["path"]) == entry["sha256"] and
                Path(entry["path"]).stat().st_size == entry["bytes"], "SOURCE_PIN")
    paths = [Path(e["path"]) for e in entries]
    old, closure_report, new, replication = [json.loads(paths[i].read_bytes()) for i in (0, 1, 5, 6)]
    r = source["selected"]
    require(r in closure_report["rows"] and r["seed"] == 7 and
            r["source"]["candidate"] == "specter2-base" and
            r["source"]["conditioning"] == ["all-mpnet-base-v2", "finbert-mean"] and
            old["reports"]["closure-v1/report.json"] == entries[1]["sha256"] and
            r["array_sha256"] == entries[3]["sha256"] and
            r["source"]["sha256"] == entries[4]["sha256"] and
            r["model_sha256"] == entries[2]["sha256"] and
            new["replication_report_sha256"] == entries[6]["sha256"] and
            replication["files"][paths[7].name] == entries[7]["sha256"] and
            replication["frozen_model_sha256"] == entries[2]["sha256"] and
            replication["frozen_landmark_profile_sha256"] == entries[4]["sha256"], "SOURCE_CHAIN")
    closure, profile, confirm = (arrays(paths[i]) for i in (3, 4, 7))
    model = json.loads(paths[2].read_bytes())
    design, evaluation = profile["design"], profile["evaluation"]
    names = ["all-mpnet-base-v2", "finbert-mean", "specter2-base"]
    normalize = lambda training, data: (data-training.mean(0))/np.where(training.std(0) == 0, 1, training.std(0))
    expected = {}
    for name, data, idx, frozen in (("calibration", profile, evaluation, closure["predictions"]),
                                   ("confirmation", confirm, np.arange(600), confirm["prediction"])):
        # Legacy frozen closure's coefficient ordering only; typed assay blocks stay separate.
        panel = np.column_stack([data[n+"__profile"][idx] for n in names[:-1]])
        calculated = prediction(model, panel)
        require(np.allclose(calculated, frozen, rtol=0, atol=1e-10), "FROZEN_CLOSURE")
        xd = profile[names[-1]+"__profile"][design]
        values = dict(candidate=normalize(xd, data[names[-1]+"__profile"][idx]), labels=data["labels"][idx])
        for i, lens in enumerate(names[:-1]):
            values[f"block_{i}"] = normalize(profile[lens+"__profile"][design], data[lens+"__profile"][idx])
        values["block_2"] = normalize(xd, frozen)
        expected[name] = values
    return expected


def donor_geometry(dz, k):
    n = len(dz)
    index = n-1 if k == "all" else k-1
    radius = np.sort(dz, axis=1)[:, index]
    members = [np.where(dz[i] <= radius[i])[0] for i in range(n)]
    return radius, np.array([len(m) for m in members]), members


def replay_donors(members, population, k_index, draw):
    n = len(members)
    rng = np.random.default_rng(np.random.SeedSequence([20261025, population, k_index, draw]))
    choices = [rng.permutation(m) for m in members]
    used = set()
    result = np.empty(n, np.int64)
    for i in rng.permutation(n):
        eligible = [j for j in choices[i] if int(j) not in used]
        result[i] = eligible[0] if eligible else choices[i][-1]
        used.add(int(result[i]))
    return result


def eligible(mapping, dz, radius):
    n = len(dz)
    require(mapping.shape == (n,) and mapping.dtype.kind in "iu" and
            np.all((mapping >= 0) & (mapping < n)), "DONOR_INDEX")
    require(all(dz[i, j] <= radius[i] for i, j in enumerate(mapping)), "DONOR_NEIGHBORHOOD")


def reject(action, code):
    try:
        action()
    except ValueError as error:
        require(str(error) == "MNLM_LOCAL_NULL_READBACK_"+code, "WRONG_REFUSAL")
        return code
    raise ValueError("MNLM_LOCAL_NULL_READBACK_NEGATIVE_ACCEPTED")


def check_case(root, pin, expected, population):
    start = time.perf_counter()
    report = read(root/"report.json", pin)
    for name, file_pin in report["files"].items():
        require(sha(root/name) == file_pin, "ARRAY_PIN")
    source, saved = arrays(root/"inputs.npz"), arrays(root/"draws.npz")
    require(source.keys() == expected.keys(), "INPUT_KEYS")
    for key, value in expected.items():
        require(np.array_equal(source[key], value), "FROZEN_SOURCE_ARRAY")
    x, y = source["candidate"], source["labels"]
    z = [source[f"block_{i}"] for i in range(3)]
    dz = distance(z)
    n = len(y)
    idx = np.arange(n)
    base_c, base_r = scan(z, y, idx)
    observed_c, observed_r = scan(z+[x], y, idx)
    for key, value in (("base_counts", base_c), ("base_radii", base_r),
                       ("observed_counts", observed_c), ("observed_radii", observed_r)):
        require(np.array_equal(saved[key], value), "OBSERVED_COUNTS")
    base, observed = bits(base_c), bits(observed_c)-bits(base_c)
    same(report["base_raw_bits"], base, "BASE_BITS")
    same(report["observed_signed_bits"], observed, "OBSERVED_BITS")
    duplicate_c, duplicate_r = scan(z+[x, x], y, idx)
    require(np.array_equal(duplicate_c, observed_c) and np.array_equal(duplicate_r, observed_r), "DUPLICATE")
    reversed_c, _ = scan([b[::-1] for b in z]+[x[::-1]], y[::-1], idx)
    reversed_b, _ = scan([b[::-1] for b in z], y[::-1], idx)
    renamed_c, _ = scan(z+[x], -y-1, idx)
    renamed_b, _ = scan(z, -y-1, idx)
    radius, widths, members = donor_geometry(dz, 1)
    identity = replay_donors(members, population, 4, 0)
    require(np.array_equal(radius, saved["identity_radius"]) and np.array_equal(identity, saved["identity"]), "IDENTITY")
    same(report["controls"], dict(duplicate_gain=0., reversed_gain=bits(reversed_c)-bits(reversed_b),
        renamed_gain=bits(renamed_c)-bits(renamed_b), unique_conditioning_states=bool(np.all(widths == 1)),
        identity_self_donors=int(np.sum(identity == idx))), "CONTROLS")
    same(report["zero_distance_multiplicity"], describe(np.sum(dz == 0, axis=1)), "ZERO_TIES")
    require(len(report["rows"]) == 76 and [(r["k"], r["draw"]) for r in report["rows"]] ==
            [(k, d) for k in (5, 15, 30, "all") for d in range(19)], "DRAW_DENOMINATOR")
    total_rows = 0
    for k_index, k in enumerate((5, 15, 30, "all")):
        values = []
        radius, widths, members = donor_geometry(dz, k)
        for draw in range(19):
            row = report["rows"][k_index*19+draw]
            key = f"{k}_{draw}"
            mapping = replay_donors(members, population, k_index, draw)
            require(np.array_equal(radius, saved[f"radius_{k}"]) and
                    np.array_equal(widths, saved[f"width_{k}"]) and
                    np.array_equal(mapping, saved["donors_"+key]), "DONOR_REPLAY")
            eligible(mapping, dz, radius)
            if k == "all":
                require(len(set(map(int, mapping))) == n, "GLOBAL_BIJECTION")
            multiplicity = np.bincount(mapping, minlength=n)
            diagnostics = dict(self_donors=int(sum(mapping == idx)), reused_donors=n-len(set(map(int, mapping))),
                largest_donor_multiplicity=int(max(multiplicity)), conditioning_displacement=describe(dz[idx, mapping]),
                candidate_mean_max_abs_drift=float(np.max(np.abs(x[mapping].mean(0)-x.mean(0)))))
            same(row["diagnostics"], diagnostics, "DONOR_DIAGNOSTICS")
            c, r = scan(z+[x[mapping]], y, idx)
            if np.any(r <= 0):
                require(row["status"] == "refused" and row["code"] == "MNLM_LOCAL_NULL_DEGENERATE_RADIUS",
                        "DRAW_REFUSAL")
            else:
                require(row["status"] == "measured" and np.array_equal(c, saved["counts_"+key]) and
                        np.array_equal(r, saved["radii_"+key]), "DRAW_COUNTS")
                value = bits(c)-base
                same(row["signed_bits"], value, "DRAW_BITS")
                values.append(value)
            total_rows += n
        median = float(np.median(values)) if values else None
        summary = dict(neighborhood_width=describe(widths), draws=19, measured=len(values), refused=19-len(values),
            surrogate=describe(values) if values else None, observed_minus_median=observed-median if values else None,
            tail_fraction=sum(v >= observed for v in values)/len(values) if values else None,
            tail_denominator=len(values), p_value=None, conditional_null_certified=False)
        same(report["summaries"][str(k)], summary, "SUMMARY")
    bad = identity.copy()
    bad[0] = int(np.argmax(dz[0]))
    negative = [reject(lambda: eligible(bad, dz, saved["identity_radius"]), "DONOR_NEIGHBORHOOD")]
    corrupt = base_c.copy()
    corrupt[0, 0] += 1
    negative.append(reject(lambda: require(np.array_equal(corrupt, base_c), "CORRUPT_COUNTS"), "CORRUPT_COUNTS"))
    negative.append(reject(lambda: same(observed+.1, observed, "CORRUPT_SUMMARY"), "CORRUPT_SUMMARY"))
    negative.append(reject(lambda: require(len(z[:-1]) == 3, "MISSING_BLOCK"), "MISSING_BLOCK"))
    coverage = sum(report["timings"].values())/report["wall_seconds"]
    require(.9 <= coverage <= 1, "TIMING_COVERAGE")
    return dict(name=root.name, report_sha256=pin, source_rows=n, surrogate_rows_recounted=total_rows,
                observed_signed_bits=observed, negative_controls=negative,
                producer_timing_coverage=coverage, wall_seconds=time.perf_counter()-start)


def run(a):
    start = time.perf_counter()
    a.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.input/"manifest.json").read_bytes())
    require(manifest["report_sha256"] == a.pin, "REPORT_PIN")
    report = read(a.input/"report.json", a.pin)
    intent = read(a.input/"intent.json", manifest["intent_sha256"])
    source = read(a.input/"sources.json", manifest["sources_sha256"])
    require(report["complete"] and all(report[k] is False for k in
            ("scientific_admission", "conditional_information_certified", "conditional_null_certified", "served")) and
            report["p_value"] is None, "CLAIMS")
    require(intent["seed"] == 20261025 and intent["neighbors"] == [5, 15, 30, "all"] and intent["draws"] == 19,
            "PREDECLARED_DESIGN")
    require(sha(intent["source_manifest"]) == intent["source_manifest_sha256"] == report["source_manifest_sha256"] and
            json.loads(Path(intent["source_manifest"]).read_bytes()) == source, "SOURCE_MANIFEST")
    for path, pin in report["code_sha256"].items():
        require(sha(path) == pin, "CODE_PIN")
    with threadpool_limits(limits=1):
        expected = expected_sources(source)
        cases = [check_case(a.input/row["name"], row["report_sha256"], expected[row["name"]], i)
                 for i, row in enumerate(report["cases"])]
    negative = reject(lambda: read(a.input/"report.json", "0"*64), "FILE_PIN")
    require(.9 <= report["timing_coverage"] <= 1, "TIMING_COVERAGE")
    result = dict(complete=True, acceptance="author-checked", scientific_admission=False,
        conditional_null_certified=False, independently_adjudicated=False, producer_sha256=a.pin,
        cases=cases, negative_controls=[negative], wall_seconds=time.perf_counter()-start,
        code_sha256=sha(__file__), boundaries=["frozen_sources_and_closure", "donor_geometry", "direct_counts_and_signed_summaries"])
    with (a.output/"report.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(report_sha256=sha(a.output/"report.json"), **result)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
