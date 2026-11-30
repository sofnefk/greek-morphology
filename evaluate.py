import csv
import os
import unicodedata
from collections import defaultdict

import spacy

MODELS = ["el_core_news_sm", "el_core_news_lg"]
TEST_FILE = "data/test_set.csv"
OUT_FILE = "results/per_row_results.csv"


def nfc(s):
    """Unicode NFC only. Keeps case."""
    return unicodedata.normalize("NFC", s).strip()


def norm(s):
    """NFC + lowercase. Always used for comparing strings."""
    return nfc(s).lower()


CONDITIONS = {"keep_case": nfc, "lowercase": norm}


def load_test_set(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            row["accepted"] = {norm(x) for x in row["accepted_lemmas"].split("|")}
            rows.append(row)
    return rows


def summarise(results, label, keep):
    print(f"\n##### {label} #####")
    for model_name in MODELS:
        stats = defaultdict(lambda: [0, 0, 0])  # total, correct, unchanged
        for r in results:
            if r["model"] != model_name or r["condition"] != "keep_case" or not keep(r):
                continue
            s = stats[r["type"]]
            s[0] += 1
            s[1] += r["correct"]
            s[2] += r["unchanged"]
        if not stats:
            continue
        print(f"\n{model_name}")
        for kind in ("regular", "stem_change", "suppletive"):
            if kind in stats:
                n, c, u = stats[kind]
                print(f"  {kind:<12} correct {c}/{n} ({100 * c / n:.0f}%) | unchanged {u}/{n}")


def per_lemma(results, model_name):
    stats = defaultdict(lambda: [0, 0])
    for r in results:
        if r["model"] == model_name and r["condition"] == "keep_case" and r["group"] == "targeted":
            stats[r["gold_lemma"]][0] += 1
            stats[r["gold_lemma"]][1] += r["correct"]
    if not stats:
        return
    print(f"\n##### PER TARGETED VERB ({model_name}, worst first) #####")
    for lemma, (n, c) in sorted(stats.items(), key=lambda kv: kv[1][1] / kv[1][0]):
        print(f"  {lemma:<14} {c}/{n}")


test_set = load_test_set(TEST_FILE)
print(f"Loaded {len(test_set)} test rows")

counts = defaultdict(int)
for row in test_set:
    counts[(row["type"], row["aspect"] or "-")] += 1
print("\nRows per type and aspect:")
for key in sorted(counts):
    print(f"  {key[0]:<12} {key[1]:<5} {counts[key]}")

results = []
for model_name in MODELS:
    try:
        nlp = spacy.load(model_name)
    except OSError:
        print(f"\n!! {model_name} not installed, skipping")
        continue

    for cond_name, prep in CONDITIONS.items():
        for row in test_set:
            doc = nlp(prep(row["sentence"]))
            predicted, pos = None, None
            for token in doc:
                if norm(token.text) == norm(row["target"]):
                    predicted, pos = norm(token.lemma_), token.pos_
                    break

            if predicted is None:
                print(f"WARNING: '{row['target']}' not found in its sentence ({model_name})")
                continue

            results.append({
                "model": model_name,
                "condition": cond_name,
                "sentence": row["sentence"],
                "target": row["target"],
                "gold_lemma": row.get("gold_lemma", ""),
                "accepted_lemmas": row["accepted_lemmas"],
                "predicted": predicted,
                "pos": pos,
                "correct": int(predicted in row["accepted"]),
                "unchanged": int(predicted == norm(row["target"])),
                "type": row["type"],
                "group": row.get("group", ""),
                "aspect": row.get("aspect", ""),
                "tense": row.get("tense", ""),
                "voice": row.get("voice", ""),
                "source": row.get("source", ""),
            })

os.makedirs("results", exist_ok=True)
with open(OUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)
print(f"\nSaved {len(results)} results to {OUT_FILE}")

summarise(results, "ALL ROWS", lambda r: True)
summarise(results, "PERFECTIVE FORMS ONLY (fair comparison)", lambda r: r["aspect"] == "Perf")
per_lemma(results, "el_core_news_lg")