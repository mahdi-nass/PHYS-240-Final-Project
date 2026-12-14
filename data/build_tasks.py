"""Build binary categorization tasks of graded a-priori difficulty from data/concepts.csv.

Difficulty tiers (assigned a priori, before any model is run):
  easy    : categories from different domains (living thing / food / body / artifact), e.g. mammal vs vehicle
  medium  : sibling categories within one domain, e.g. mammal vs bird, fruit vs vegetable, tool vs clothing
  hard    : fine-grained or non-obvious splits:
              - WordNet sub-orders inside a category (carnivore vs ungulate mammals)
              - nested THINGS sub-categories vs the rest (outerwear vs other clothing, farm animal vs other animals)
              - semantically associated categories (kitchen tool vs kitchen appliance, toy vs sports equipment)
              - THINGSplus property-tercile splits inside a category (large vs small mammals, heavy vs light tools)
  control : random splits (within one category, or of the union of two categories) -> chance expected

A word may carry several THINGS labels; words belonging to both sides of a task are removed from both.
Each side is capped at MAX_P words (random subsample, fixed seed) and must have >= MIN_P words.
Output: data/tasks.json

Run: python -m data.build_tasks
"""
import itertools
import json

import numpy as np
import pandas as pd

SEED = 0
MIN_P, MAX_P = 18, 50

DOMAIN = {
    "living": ["mammal", "bird", "sea animal", "insect", "plant"],
    "food": ["fruit", "vegetable", "dessert", "breakfast food", "drink", "seafood"],
    "body": ["body part"],
    "artifact": ["clothing", "tool", "vehicle", "weapon", "musical instrument", "furniture", "electronic device",
                 "container", "sports equipment", "toy", "home decor", "jewelry"],
}


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv("data/concepts.csv").fillna({"categories": "", "wn_ancestors": ""})
    df["cats"] = df.categories.map(lambda s: set(s.split("|")) - {""})
    members = {}
    for w, cs in zip(df.word, df.cats):
        for c in cs:
            members.setdefault(c, set()).add(w)
    by_word = df.set_index("word")

    tasks = []

    def cap(ws):
        ws = sorted(ws)
        if len(ws) > MAX_P:
            ws = sorted(rng.choice(ws, MAX_P, replace=False).tolist())
        return ws

    def add(tier, kind, name_a, wa, name_b, wb, note=""):
        wa, wb = set(wa), set(wb)
        both = wa & wb
        wa, wb = wa - both, wb - both
        if len(wa) < MIN_P or len(wb) < MIN_P:
            print(f"  skip {tier}:{name_a} vs {name_b} ({len(wa)}, {len(wb)})")
            return
        tasks.append(dict(id=f"t{len(tasks):03d}", tier=tier, kind=kind, a=name_a, b=name_b,
                          words_a=cap(wa), words_b=cap(wb), note=note))

    # ---------------- easy: cross-domain pairs ----------------
    doms = list(DOMAIN)
    cross = [(a, b) for d1, d2 in itertools.combinations(doms, 2) for a in DOMAIN[d1] for b in DOMAIN[d2]]
    cross = [cross[i] for i in rng.permutation(len(cross))]
    n_easy = 0
    for a, b in cross:
        if n_easy >= 36:
            break
        before = len(tasks)
        add("easy", "cross-domain", a, members[a], b, members[b])
        n_easy += len(tasks) > before

    # ---------------- medium: within-domain siblings ----------------
    sib = [(a, b) for d in doms for a, b in itertools.combinations(DOMAIN[d], 2)]
    # keep all living/food sibling pairs, subsample artifact pairs
    liv_food = [p for p in sib if p[0] in DOMAIN["living"] + DOMAIN["food"]]
    art = [p for p in sib if p[0] in DOMAIN["artifact"]]
    art = [art[i] for i in rng.permutation(len(art))][:24]
    for a, b in liv_food + art:
        add("medium", "sibling", a, members[a], b, members[b])

    # ---------------- hard ----------------
    def wn_members(cat, synset):
        return {w for w in members[cat] if synset in by_word.loc[w, "wn_ancestors"].split("|")}

    mam = members["mammal"]
    carn, ung = wn_members("mammal", "carnivore.n.01"), wn_members("mammal", "ungulate.n.01")
    add("hard", "wordnet-subordinate", "carnivore", carn, "ungulate", ung)
    add("hard", "wordnet-subordinate", "carnivore", carn, "other mammal", mam - carn)
    add("hard", "wordnet-subordinate", "ungulate", ung, "other mammal", mam - ung)
    food = members["food"]
    add("hard", "wordnet-subordinate", "edible fruit/veg", members["fruit"] | members["vegetable"],
        "other food", food - members["fruit"] - members["vegetable"])
    hw = members["hardware"]
    add("hard", "wordnet-subordinate", "hand tool", wn_members("tool", "hand_tool.n.01"), "other tool",
        members["tool"] - wn_members("tool", "hand_tool.n.01"))
    # nested sub-category vs rest of the parent
    for sub, parent in [("farm animal", "animal"), ("bird", "animal"), ("sea animal", "animal"),
                        ("women's clothing", "clothing"), ("headwear", "clothing"), ("outerwear", "clothing"),
                        ("watercraft", "vehicle"), ("breakfast food", "food"), ("dessert", "food"),
                        ("seafood", "food"), ("kitchen tool", "tool"), ("garden tool", "tool"),
                        ("construction equipment", "tool"), ("fastener", "hardware"), ("lighting", "home decor")]:
        add("hard", "nested-subcategory", sub, members[sub], f"other {parent}", members[parent] - members[sub])
    # semantically associated categories
    for a, b in [("kitchen tool", "kitchen appliance"), ("toy", "sports equipment"), ("toy", "game"),
                 ("electronic device", "home appliance"), ("clothing", "clothing accessory"),
                 ("tool", "hardware"), ("school supply", "office supply"), ("arts and crafts supply", "school supply"),
                 ("medical equipment", "scientific equipment"), ("personal hygiene item", "home decor"),
                 ("dessert", "breakfast food"), ("sea animal", "seafood"), ("construction equipment", "vehicle"),
                 ("weapon", "tool"), ("container", "kitchen tool"), ("furniture", "home decor")]:
        add("hard", "associated", a, members[a], b, members[b])
    # property tercile splits inside a category
    for cat, prop, lo_name, hi_name in [
        ("mammal", "size_mean", "small mammal", "large mammal"),
        ("animal", "property_pleasant_mean", "unpleasant animal", "pleasant animal"),
        ("animal", "property_heavy_mean", "light animal", "heavy animal"),
        ("food", "property_natural_mean", "processed food", "natural food"),
        ("food", "property_pleasant_mean", "less pleasant food", "pleasant food"),
        ("tool", "property_heavy_mean", "light tool", "heavy tool"),
        ("container", "size_mean", "small container", "large container"),
        ("clothing", "property_precious_mean", "cheap clothing", "precious clothing"),
        ("vehicle", "size_mean", "small vehicle", "large vehicle"),
        ("electronic device", "property_grasp_mean", "non-graspable device", "graspable device"),
        ("hardware", "size_mean", "small hardware", "large hardware"),
    ]:
        ws = sorted(members[cat])
        vals = by_word.loc[ws, prop].astype(float)
        vals = vals.dropna()
        lo, hi = vals.quantile(1 / 3), vals.quantile(2 / 3)
        add("hard", "property-tercile", lo_name, vals[vals <= lo].index, hi_name, vals[vals >= hi].index,
            note=f"{cat}: {prop} bottom vs top tercile")

    # ---------------- control: random splits ----------------
    for cat in ["mammal", "food", "clothing", "tool", "vehicle", "container", "hardware", "animal"]:
        ws = sorted(members[cat])
        perm = rng.permutation(ws)
        h = len(perm) // 2
        add("control", "random-within", f"{cat} random half 1", perm[:h], f"{cat} random half 2", perm[h:])
    for a, b in [("mammal", "vehicle"), ("fruit", "tool"), ("clothing", "bird"), ("vegetable", "furniture"),
                 ("musical instrument", "sea animal"), ("weapon", "dessert")]:
        ws = sorted((members[a] | members[b]) - (members[a] & members[b]))
        perm = rng.permutation(ws)
        h = len(perm) // 2
        add("control", "random-mixed", f"{a}+{b} random half 1", perm[:h], f"{a}+{b} random half 2", perm[h:],
            note="union of two categories, randomly split")

    json.dump(tasks, open("data/tasks.json", "w"), indent=1)
    t = pd.DataFrame(tasks)
    t["Pa"], t["Pb"] = t.words_a.map(len), t.words_b.map(len)
    print(t.groupby(["tier", "kind"]).size().to_string())
    print(f"total {len(t)} tasks; P range {min(t.Pa.min(), t.Pb.min())}-{max(t.Pa.max(), t.Pb.max())}; "
          f"median P {np.median(np.r_[t.Pa, t.Pb])}")
    words = sorted(set(itertools.chain(*t.words_a, *t.words_b)))
    print(f"{len(words)} distinct words used")


if __name__ == "__main__":
    main()
