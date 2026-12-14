"""Build the concept/word table from THINGS (Hebart et al. 2019; THINGSplus, Stoinski et al. 2023).

Inputs (data/raw/, downloaded from osf.io/jum2f):
  concepts-metadata_things.tsv   1,854 concepts with WordNet ids, frequencies, homonym counts
  category53_long-format.tsv     53 human-curated (overlapping, partly nested) category labels
  property-ratings.tsv           THINGSplus property norms (size, heavy, natural, manmade, lives, pleasant...)

Filters (logged in LOG.md):
  * single orthographic word, alphabetic
  * not a homonym inside THINGS ("Number of word meanings in list" == 1; drops bat/calf/tank duplicates)
  * wordfreq Zipf >= 2.0 (English)
Output: data/concepts.csv (one row per word; categories joined with '|').

Run: python -m data.build_concepts
"""
from pathlib import Path

import pandas as pd
from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

RAW = Path("data/raw")
MIN_ZIPF = 2.0
PROPS = ["size_mean", "property_heavy_mean", "property_natural_mean", "property_manmade_mean",
         "property_lives_mean", "property_moves_mean", "property_pleasant_mean", "property_precious_mean",
         "property_grasp_mean", "property_arousal_mean"]


def wordnet_ancestors(synset_name: str) -> str:
    try:
        s = wn.synset(synset_name)
    except Exception:
        return ""
    anc = {h.name() for path in s.hypernym_paths() for h in path}
    return "|".join(sorted(anc))


def main():
    meta = pd.read_csv(RAW / "concepts-metadata_things.tsv", sep="\t")
    cats = pd.read_csv(RAW / "category53_long-format.tsv", sep="\t")
    props = pd.read_csv(RAW / "property-ratings.tsv", sep="\t", index_col=0)

    meta = meta[~meta["Word"].str.contains(" ") & meta["Word"].str.isalpha()]
    meta = meta[meta["Number of word meanings in list"] == 1]
    meta = meta.assign(zipf=meta["Word"].map(lambda w: zipf_frequency(w, "en")))
    meta = meta[meta.zipf >= MIN_ZIPF]

    catmap = cats.groupby("uniqueID")["category"].apply(lambda s: "|".join(sorted(set(s))))
    df = pd.DataFrame({
        "word": meta["Word"].str.lower(),
        "uniqueID": meta["uniqueID"],
        "wordnet": meta["Wordnet ID4"],
        "zipf": meta["zipf"],
        "concreteness": meta["Concreteness (M)"],
    })
    df["categories"] = df["uniqueID"].map(catmap).fillna("")
    p = props.set_index("uniqueID")[PROPS]
    df = df.join(p, on="uniqueID")
    df["wn_ancestors"] = df["wordnet"].map(wordnet_ancestors)
    df = df.drop_duplicates("word").sort_values("word").reset_index(drop=True)
    df.to_csv("data/concepts.csv", index=False)
    print(f"{len(df)} words; {(df.categories != '').sum()} with a category label")
    counts = df.categories.str.split("|").explode().value_counts()
    print(counts.to_string())


if __name__ == "__main__":
    main()
