"""Map Apoikia ancient group labels to modern population labels.

Writes a relabelled EIGENSTRAT .ind (ancient labels replaced by the modern
label, or ``None`` for outgroups) and a review CSV with one row per ancient
group. The .geno and .snp files are linked unchanged.
"""

import csv
import os
from collections import Counter

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
APOIKIA = os.path.join(ROOT, "data", "01_simulated", "Apoikia")
SRC_PREFIX = os.path.join(APOIKIA, "Present_study_PLUS_PUBLIC_ANCIENT_AND_MODERN", "apoikia.1240K.ANCIENT.HO.MODERN")
DST_PREFIX = os.path.join(APOIKIA, "Present_study_PLUS_PUBLIC_ANCIENT_AND_MODERN", "apoikia.1240K.ANCIENT.HO.MODERN.labelled")
N_ANCIENT = 691

# Hunter-gatherers, Epipalaeolithic and PPN groups, and groups without a
# plausible modern counterpart in the modern set are outgroups.
OUTGROUP = {
    "Serbia_IronGates_Mesolithic", "Serbia_IronGates_Mesolithic_o",
    "Serbia_IronGates_Mesolithic_dup.VLASA32.SG",
    "Russia_Karelia_HG", "Russia_MA1_HG.SG", "Russia_Samara_HG", "Russia_AfontovaGora3",
    "Spain_HG.SG", "Switzerland_Bichon.SG", "Italy_North_Villabruna_HG",
    "Morocco_Iberomaurusian", "Israel_Natufian", "Israel_Natufian_lc", "Israel_Natufian_d_lc",
    "Turkey_Epipaleolithic", "Turkey_PPNA", "Iraq_PPNA",
    "Jordan_PPNB", "Jordan_PPNB_lc", "Jordan_PPNC",
    "Georgia_Kotias.SG", "Georgia_Satsurblia.SG",
    "Egypt_ThirdIntermediatePeriod",
}

# Countries without a modern sample in the modern set (and Alalakh, outside
# the modern regional coverage): all their ancient groups are outgroups.
OUTGROUP_PREFIXES = ("Macedonia_", "Montenegro_", "Serbia_", "Turkey_Alalakh")

# Explicit assignments that override the regional rules below.
EXPLICIT = {
    "Russia_Samara_EBA_Yamnaya": "Russian",
    "Russia_Steppe_Maikop": "Adygei",
    "Russia_Caucasus_EBA_Yamnaya": "Balkar",
    "Italy_North_BellBeaker_1": "Italian_North",
    "Italy_North_BellBeaker_2": "Italian_North",
    "Italy_North_BellBeaker_3": "Italian_North",
    "Turkey_Persian_noUDG": "Turkish",
    "Israel_MLBA": "Palestinian",
    "Jordan_LBA": "Jordanian",
}

# Cretan sites (metadata locality "Crete" or Minoan/Cretan labels).
CRETAN = {
    "Aposelemis_N", "Aposelemis_LBA", "HgCharalambos_EMBA", "Chania_LBA", "Mygdalia",
    "Greece_MiddleMinoan", "Greece_Minoan_Lassithi", "Greece_Minoan_Kephala_Petras.SG",
}

# Greek sites by name (labels carry the site name, not a country prefix).
GREEK_SITES = (
    "Aidonia", "GlykaNera", "Krousonas", "Koukounaries", "Lazarides",
    "NeaStyra", "Tiryns", "Perachora", "Sarakenos", "Theopetra", "Ten_Pel", "Amv_", "Amm_",
)


def is_outgroup(label):
    return label in OUTGROUP or label.startswith(OUTGROUP_PREFIXES)


def regional_rule(label):
    """Return (modern_label, rule_description) for a non-outgroup ancient label."""
    if label in EXPLICIT:
        return EXPLICIT[label], "explicit assignment"
    if label in CRETAN:
        return "Cretan", "Crete (Minoan/Cretan site)"
    if label.startswith(GREEK_SITES) or label.startswith("Greece_"):
        return "Greek", "Greek mainland/islands"
    if label.startswith("Iran_"):
        return "Iranian", "Iranian plateau"
    if label.startswith("Italy_Sardinia"):
        return "Sardinian", "Sardinia"
    if label.startswith(("Italy_Sicily", "Sicily_")):
        return "Sicilian", "Sicily"
    if label.startswith(("Italy_Lazio", "Italy_Tuscany", "Italy_Tarquinia", "Italy_CasalBertone")):
        return "Italian_Central", "Central Italy"
    if label.startswith(("Italy_Ordona", "Italy_Salapia", "Italy_SanGiovanni")):
        return "Italian_South", "Apulia (no metadata; locality from group label)"
    if label.startswith("Croatia_"):
        return "Croatian", "Croatia"
    if label.startswith("Bulgaria_"):
        return "Bulgarian", "Bulgaria"
    if label.startswith("Albania_"):
        return "Albanian", "Albania"
    if label.startswith("Turkey_") or label.startswith("Anatolia_"):
        return "Turkish", "Anatolia"
    raise ValueError(f"No rule for ancient label: {label}")


def main():
    with open(SRC_PREFIX + ".ind", encoding="utf-8") as fh:
        lines = [line.rstrip("\n") for line in fh if line.strip()]

    ancient_labels = Counter(line.split()[2] for line in lines[:N_ANCIENT])
    mapping = {}
    for label in ancient_labels:
        if is_outgroup(label):
            mapping[label] = ("None", "outgroup (no modern equivalent)")
        else:
            mapping[label] = regional_rule(label)

    relabelled = []
    for i, line in enumerate(lines):
        if i >= N_ANCIENT:
            relabelled.append(line)
            continue
        stripped = line.rstrip()
        old_label = stripped.split()[2]
        head = stripped[: stripped.rfind(old_label)]
        relabelled.append(head + mapping[old_label][0])
    with open(DST_PREFIX + ".ind", "w", encoding="utf-8") as fh:
        fh.write("\n".join(relabelled) + "\n")

    for ext in (".geno", ".snp"):
        dst = DST_PREFIX + ext
        if not os.path.lexists(dst):
            os.symlink(os.path.basename(SRC_PREFIX) + ext, dst)

    csv_path = os.path.join(APOIKIA, "ancient_to_modern_mapping.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ancient_label", "n_individuals", "modern_label", "rationale"])
        for label, count in sorted(ancient_labels.items(), key=lambda kv: (mapping[kv[0]][0], kv[0])):
            writer.writerow([label, count, mapping[label][0], mapping[label][1]])

    n_none = sum(c for lbl, c in ancient_labels.items() if mapping[lbl][0] == "None")
    print(f"ancient groups: {len(ancient_labels)}; individuals labelled None: {n_none}")
    print(f"wrote {DST_PREFIX}.ind and {csv_path}")


if __name__ == "__main__":
    main()
