import csv
import glob
import os
import random
import unicodedata
from collections import Counter

random.seed(42)  # same sample every run

CONLLU_GLOB = "treebank/**/*.conllu"
OUT_FILE = "data/test_draft.csv"
RANDOM_ROWS = 40             # control rows from all other verbs
MIN_TOKENS = 10              # sentence length filter
MAX_PER_LEMMA = 2            # max rows per lemma in the random part
MAX_TARGETED_PER_LEMMA = 6   # max rows per lemma in the targeted part

# ---------------------------------------------------------------
# EDIT THIS: the type of the PERFECTIVE forms (aorist / future /
# subjunctive) of each verb. Allowed words:
#   regular | stem_change | suppletive
# Spelling must match the treebank, WITH accents.
# ---------------------------------------------------------------
LEMMA_TYPE = {
    # suppletive: completely different root
    "βλέπω": "suppletive",
    "λέω": "suppletive",
    "λέγω": "suppletive",
    "τρώω": "suppletive",
    "τρώγω": "suppletive",
    # irregular, but part of the stem is shared
    "έρχομαι": "stem_change",
    "παίρνω": "stem_change",
    "βρίσκω": "stem_change",
    "δίνω": "stem_change",
    "μπαίνω": "stem_change",
    "βγαίνω": "stem_change",
    "ανεβαίνω": "stem_change",
    "πηγαίνω": "stem_change",
    "πίνω": "stem_change",
    "πεθαίνω": "stem_change",
    "αποτυγχάνω": "stem_change",
    "απολαμβάνω": "stem_change",
    "βγάζω": "stem_change",
    # borderline: you decide
    "αυξάνω": "stem_change",
    "αποδεικνύω": "stem_change",
    "βουτώ": "stem_change",
    # regular controls (their past forms follow general rules)
    "αντέχω": "regular",
    "αποτελώ": "regular",
    "αφαιρώ": "regular",
    "αποσπώ": "regular",
    "γελώ": "regular",
}

# Extra lemmas we also accept as correct
VARIANTS = {
    "λέω": ["λέγω"],
    "λέγω": ["λέω"],
    "τρώω": ["τρώγω"],
    "τρώγω": ["τρώω"],
}

# Irregular stems show up in perfective forms
TARGET_ONLY_PERFECTIVE = True


def nfc(s):
    return unicodedata.normalize("NFC", s)


LEMMA_TYPE = {nfc(k): v for k, v in LEMMA_TYPE.items()}
VARIANTS = {nfc(k): [nfc(x) for x in v] for k, v in VARIANTS.items()}


def accepted_lemmas(lemma, voice):
    options = [lemma] + VARIANTS.get(lemma, [])
    if voice == "Pass":  # passive forms: also accept the -ομαι lemma
        for l in list(options):
            if l.endswith("ω"):
                options.append(l[:-1] + "ομαι")
            elif l.endswith("ώ"):
                options.append(l[:-1] + "ούμαι")
    return "|".join(dict.fromkeys(options))


def parse_feats(feats):
    if feats == "_":
        return {}
    return dict(f.split("=", 1) for f in feats.split("|") if "=" in f)


def read_conllu(path):
    """Yield (sentence text, list of token rows) for each sentence."""
    text, tokens = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# text = "):
                text = line[len("# text = "):]
            elif line.startswith("#"):
                continue
            elif line == "":
                if text and tokens:
                    yield text, tokens
                text, tokens = None, []
            else:
                cols = line.split("\t")
                if len(cols) < 6 or "-" in cols[0] or "." in cols[0]:
                    continue
                tokens.append(cols)
    if text and tokens:
        yield text, tokens


files = glob.glob(CONLLU_GLOB, recursive=True)
# Only data the spaCy models did NOT train on: GUD (all files) + GDT test
files = [p for p in files if os.path.basename(p).startswith("el_gud") or os.path.basename(p) == "el_gdt-ud-test.conllu"]
print(f"Found {len(files)} .conllu files")

targeted, general = [], []
for path in files:
    source = os.path.basename(path)
    for text, tokens in read_conllu(path):
        if len(tokens) < MIN_TOKENS:
            continue
        forms = [t[1].lower() for t in tokens]
        for t in tokens:
            form, lemma, upos = t[1], nfc(t[2]), t[3]
            if upos != "VERB":
                continue
            # the form must appear exactly once, so matching is unambiguous
            if forms.count(form.lower()) != 1 or form not in text:
                continue
            feats = parse_feats(t[5])
            row = {
                "sentence": text,
                "target": form,
                "accepted_lemmas": accepted_lemmas(lemma, feats.get("Voice", "")),
                "type": "",
                "group": "",
                "gold_lemma": lemma,
                "tense": feats.get("Tense", ""),
                "aspect": feats.get("Aspect", ""),
                "mood": feats.get("Mood", ""),
                "verbform": feats.get("VerbForm", ""),
                "voice": feats.get("Voice", ""),
                "source": source,
            }
            if lemma in LEMMA_TYPE:
                if (not TARGET_ONLY_PERFECTIVE) or feats.get("Aspect") == "Perf":
                    row["group"] = "targeted"
                    row["type"] = LEMMA_TYPE[lemma]
                    targeted.append(row)
            else:
                row["group"] = "random"
                row["type"] = "regular"  # assumed, YOU scan the lemma list
                general.append(row)

random.shuffle(targeted)
random.shuffle(general)

rows, used_sentences = [], set()

per_lemma = Counter()
for c in targeted:
    lemma = c["gold_lemma"]
    if per_lemma[lemma] < MAX_TARGETED_PER_LEMMA and c["sentence"] not in used_sentences:
        rows.append(c)
        used_sentences.add(c["sentence"])
        per_lemma[lemma] += 1
n_targeted = len(rows)

per_lemma = Counter()
n_random = 0
for c in general:
    if n_random >= RANDOM_ROWS:
        break
    lemma = c["gold_lemma"]
    if per_lemma[lemma] < MAX_PER_LEMMA and c["sentence"] not in used_sentences:
        rows.append(c)
        used_sentences.add(c["sentence"])
        per_lemma[lemma] += 1
        n_random += 1

rows.sort(key=lambda r: (r["type"], r["gold_lemma"]))

os.makedirs("data", exist_ok=True)
with open(OUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"\nWrote {len(rows)} rows to {OUT_FILE} ({n_targeted} targeted, {n_random} random)")
print("Rows per type:", dict(Counter(r["type"] for r in rows)))
print("\nLemmas in the RANDOM part (check for irregular verbs!):")
print(", ".join(sorted({r["gold_lemma"] for r in rows if r["group"] == "random"})))