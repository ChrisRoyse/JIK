"""Whole-population A2 anchors for the three fixed questions (a2-full-population-v1, MNLM #12).

Predeclared 2026-10-31 before any reading of the new rows. The questions, their
six classes and every text/label rule are unchanged from a2-calibration500-v1
and a2-domain-record-v2; only the per-class cap of 84 is removed:
  membership  an entity's family is its first P31 triple whose object is a family class (anchor_domains.CLASSES);
  label       the first triple of the property (shard order), kept only if it is one of the six fixed classes;
  text        the full canonical Wikidata5m description (restore_anchor_text rule, no character cap), read
              through canon.common.iter_canon_docs under the manifest blake3, each record's n/b3 checked;
  rows        every qualifying entity with text, in sha256("20261031|a2-full|entity") order; one row per entity
              per family, shared by that family's questions; no class balancing or resampling;
  chunks      text.chunk_spans (lossless-sentence-spans-v1), exactly as the calibration population.
Lineage checks (fail closed): every a2-calibration500-v1 anchor row reappears with the same label and text
hash, and every a2-domain-record-v3 row that qualifies is the historical cut of the full text. Duplicate description texts
are grouped by text hash so a reader can keep a group on one side of any split.
Output is in the calibration publication format read by text.window_readings.load_chunks.
Cost: one streaming pass over the triples, one over the texts, O(statements + texts + selected characters).
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import blake3
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from canon.common import iter_canon_docs
from senses.trajectory_population import publish
from text.anchor_domains import CLASSES, SHARDS, cut, lines
from text.chunk_spans import chunk_spans, CONTRACT

SCHEMA = "a2-full-population-v1"
SEED = 20261031
QUESTIONS = {"biomedical": ("P1057", "P1995"), "science": ("P123",)}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def need(ok, code):
    if not ok:
        raise ValueError("MNLM_FULL_ANCHOR_" + code)


def fixed_questions(calibration):
    report = json.loads((calibration / "report.json").read_bytes()); classes, old = {}, {}
    for family, props in QUESTIONS.items():
        summary_raw = (calibration / family / "summary.json").read_bytes()
        need(sha(summary_raw) == report["families"][family]["summary_sha256"], "CALIBRATION_PIN")
        anchors_raw = (calibration / family / "anchors.json").read_bytes()
        need(sha(anchors_raw) == json.loads(summary_raw)["anchors_sha256"], "CALIBRATION_ANCHORS")
        anchors = json.loads(anchors_raw)
        need(set(props) <= set(anchors), "CALIBRATION_QUESTIONS")
        chunks = pq.read_table(calibration / family / "chunks/atoms.parquet", columns=["row", "entity", "source_sha256"]).to_pylist()
        entity = {c["row"]: c["entity"] for c in chunks}; text_hash = {c["entity"]: c["source_sha256"] for c in chunks}
        for prop in props:
            classes[family, prop] = anchors[prop]["classes"]
            old[family, prop] = {entity[r]: (label, text_hash[entity[r]]) for r, label in zip(anchors[prop]["rows"], anchors[prop]["labels"])}
    return classes, old, sha((calibration / "report.json").read_bytes())


def scan(canon, classes):
    family_of = {}
    for family, cs in CLASSES.items():
        for c in cs:
            family_of.setdefault(c, family)
    props = {p for ps in QUESTIONS.values() for p in ps}
    family, first = {}, {}
    for shard in SHARDS:
        for line in lines(canon / f"{shard}.jsonl.zst"):
            f = json.loads(line)["f"]
            if f["p"] == "P31":
                if f["o"] in family_of and f["s"] not in family:
                    family[f["s"]] = family_of[f["o"]]
            elif f["p"] in props:
                first.setdefault((f["s"], f["p"]), f["o"])
    labels = defaultdict(dict)
    for (s, p), o in first.items():
        fam = family.get(s)
        if fam in QUESTIONS and p in QUESTIONS[fam] and o in classes[fam, p]:
            labels[fam, s][p] = classes[fam, p].index(o)
    manifest = [json.loads(l) for l in (canon / "manifest.jsonl").read_bytes().splitlines()]
    shard = [r for r in manifest if r.get("shard") == "wikidata5m_text"]
    need(len(shard) == 1 and shard[0]["kind"] == "prose" and shard[0]["contract"] == "canon-v1", "TEXT_MANIFEST")
    texts, count = {}, 0
    wanted = {s for _, s in labels}
    for rec in iter_canon_docs(canon, "wikidata5m_text", expected_blake3=shard[0]["out_blake3"]):
        count += 1; q = rec["f"].get("entity_id")
        if q in wanted and q not in texts and rec["text"].strip():
            raw = rec["text"].encode("utf-8")
            need(rec["n"] == len(raw) and rec["b3"] == blake3.blake3(raw).hexdigest()[:32], "CANONICAL_RECORD")
            texts[q] = rec["text"]
    need(count == shard[0]["docs"], "TEXT_ROWS")
    return labels, texts


def build(a):
    started = time.perf_counter(); need(not a.output.exists(), "EXISTS")
    classes, old, calibration_pin = fixed_questions(a.calibration)
    labels, texts = scan(a.canon, classes); scanned = time.perf_counter()
    a.output.mkdir(parents=True); families = {}
    for family, props in sorted(QUESTIONS.items()):
        entities = sorted((s for f, s in labels if f == family and s in texts),
                          key=lambda s: (sha(f"{SEED}|a2-full|{s}".encode()), s))
        rows = [dict(entity=s, text=texts[s], text_sha256=sha(texts[s].encode()),
                     labels={p: labels[family, s].get(p) for p in props}) for s in entities]
        index = {r["entity"]: i for i, r in enumerate(rows)}
        anchors, lineage = {}, {}
        for p in props:
            chosen = [i for i, r in enumerate(rows) if r["labels"][p] is not None]
            anchors[p] = dict(classes=classes[family, p], rows=chosen, labels=[rows[i]["labels"][p] for i in chosen],
                              per_class=None, rule="all-qualifying-entities")
            kept = [e for e in old[family, p] if e in index and (rows[index[e]]["labels"][p], rows[index[e]]["text_sha256"]) == old[family, p][e]]
            need(len(kept) == len(old[family, p]), "CALIBRATION_LINEAGE")
            lineage[p] = dict(calibration500_rows=len(old[family, p]), reproduced_with_same_label_and_text=len(kept))
        record_rows = [json.loads(l) for l in (a.records / family / "rows.jsonl").read_bytes().splitlines()]
        same = [r for r in record_rows if r["entity"] in index]
        need(all(cut(rows[index[r["entity"]]]["text"]) == r["text"] for r in same), "RECORD_TEXT_LINEAGE")
        groups = Counter(r["text_sha256"] for r in rows)
        dest = a.output / family; (dest / "chunks").mkdir(parents=True)
        with (dest / "rows.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
        anchor_raw = json.dumps(anchors, sort_keys=True, separators=(",", ":")).encode()
        (dest / "anchors.json").write_bytes(anchor_raw)
        chunks = []
        for i, r in enumerate(rows):
            spans = chunk_spans(r["text"])
            need("".join(s["text"] for s in spans) == r["text"], "CHUNK_COVERAGE")
            chunks.extend({**s, "row": i, "entity": r["entity"], "chunk": j, "source_sha256": r["text_sha256"]}
                          for j, s in enumerate(spans))
        buf = io.BytesIO(); pq.write_table(pa.Table.from_pylist(chunks), buf, compression="zstd"); body = buf.getvalue()
        (dest / "chunks/atoms.parquet").write_bytes(body)
        summary = dict(schema=SCHEMA, family=family, anchor_family="A2", seed=SEED, chunker=CONTRACT,
                       rows_sha256=sha((dest / "rows.jsonl").read_bytes()), anchors_sha256=sha(anchor_raw),
                       chunks_sha256=sha(body), entities=len(rows), chunks=len(chunks),
                       source_characters=sum(len(r["text"]) for r in rows),
                       anchors={p: dict(n=len(anchors[p]["rows"]), classes=anchors[p]["classes"],
                                        per_class=[anchors[p]["labels"].count(k) for k in range(len(anchors[p]["classes"]))])
                                for p in props},
                       lineage=dict(questions=lineage, record_rows_checked=len(same)),
                       duplicate_text_groups=sum(1 for v in groups.values() if v > 1),
                       rows_in_duplicate_groups=sum(v for v in groups.values() if v > 1),
                       calibration_only=True, served=False, scientific_admission=False)
        publish(dest / "summary.json", summary)
        families[family] = dict(summary_sha256=sha((dest / "summary.json").read_bytes()), ready=sorted(props),
                                entities=len(rows), chunks=len(chunks))
        print(json.dumps({family: summary["anchors"], "chunks": len(chunks)}), flush=True)
    report = dict(schema=SCHEMA + "-publication", families=families, errors=[], complete=True, calibration_only=True,
                  scientific_admission=False, served=False, calibration500_report_sha256=calibration_pin,
                  code_sha256=sha(Path(__file__).read_bytes()),
                  timing=dict(scan_seconds=scanned - started, wall_seconds=time.perf_counter() - started))
    publish(a.output / "report.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("canon", "calibration", "records", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(build(p.parse_args())["families"]))
