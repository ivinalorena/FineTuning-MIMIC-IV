import argparse
import gzip
import hashlib
from pathlib import Path

import pandas as pd

from experiment import ROOT, SEED


ADMISSION_KEYS = ["subject_id", "hadm_id"]
NOTE_TYPES = {"note_id": "string", "subject_id": "Int64", "hadm_id": "Int64"}


def build_cohort(diagnoses_path, discharge_path):
    diagnosis_types = {"subject_id": "Int64", "hadm_id": "Int64",
                       "icd_code": "string", "icd_version": "Int8"}
    with pd.read_csv(
        diagnoses_path, usecols=list(diagnosis_types), dtype=diagnosis_types,
        chunksize=500_000,
    ) as reader:
        labels = pd.concat(
            [chunk.loc[chunk["icd_version"].eq(10), ADMISSION_KEYS + ["icd_code"]]
             for chunk in reader],
            ignore_index=True,
        ).drop_duplicates()

    with pd.read_csv(
        discharge_path, usecols=list(NOTE_TYPES), dtype=NOTE_TYPES, chunksize=50_000,
    ) as reader:
        metadata = pd.concat(list(reader), ignore_index=True)

    admissions = labels[ADMISSION_KEYS].drop_duplicates()
    notes = metadata.dropna(subset=ADMISSION_KEYS).merge(
        admissions, on=ADMISSION_KEYS, how="inner", validate="many_to_one",
    )
    note_ids = set(notes["note_id"])

    with pd.read_csv(
        discharge_path, usecols=[*NOTE_TYPES, "text"],
        dtype={**NOTE_TYPES, "text": "string"}, chunksize=20_000,
    ) as reader:
        texts = pd.concat(
            [chunk.loc[chunk["note_id"].isin(note_ids)] for chunk in reader],
            ignore_index=True,
        )
    assert len(texts) == len(notes) and texts["note_id"].is_unique
    assert set(texts["note_id"]) == note_ids

    eligible = labels.merge(
        notes[ADMISSION_KEYS].drop_duplicates(),
        on=ADMISSION_KEYS, how="inner", validate="many_to_one",
    )
    codes = eligible.groupby(ADMISSION_KEYS, as_index=False).agg(
        codes=("icd_code", lambda values: sorted(set(values))),
    )
    cohort = texts.merge(
        codes, on=ADMISSION_KEYS, how="left", validate="one_to_one", indicator=True,
    )
    assert cohort["_merge"].eq("both").all()
    cohort = cohort.drop(columns="_merge")
    cohort["n_cids"] = cohort["codes"].map(len)
    assert cohort["n_cids"].gt(0).all()

    text = cohort["text"].fillna("")
    cohort["n_caracteres"] = text.str.len()
    cohort["n_palavras"] = text.str.count(r"\S+")
    cohort["texto_hash"] = text.map(
        lambda value: hashlib.sha256(" ".join(value.split()).encode("utf-8")).hexdigest()
    )
    return cohort


def split_patients(cohort):
    patients = (
        cohort["subject_id"].drop_duplicates().sort_values()
        .sample(frac=1, random_state=SEED).tolist()
    )
    train_end = int(len(patients) * 0.80)
    validation_end = train_end + int(len(patients) * 0.10)
    groups = {
        "treino": patients[:train_end],
        "validacao": patients[train_end:validation_end],
        "teste": patients[validation_end:],
    }
    assignment = {patient: split for split, ids in groups.items() for patient in ids}
    manifest = cohort[["note_id", "subject_id", "hadm_id"]].assign(
        particao=cohort["subject_id"].map(assignment),
    )
    assert manifest["particao"].notna().all()
    assert manifest.groupby("subject_id")["particao"].nunique().eq(1).all()
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Monta a coorte ICD-10-CM e divide por paciente.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "MIMIC")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    cohort = build_cohort(
        args.data_dir / "mimiciv/3.1/hosp/diagnoses_icd.csv.gz",
        args.data_dir / "mimic-iv-note/2.2/note/discharge.csv.gz",
    )
    manifest = split_patients(cohort)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cohort_path = args.output_dir / "coorte_icd10.jsonl.gz"
    cohort_tmp = cohort_path.with_suffix(".gz.tmp")
    with gzip.open(cohort_tmp, "wt", encoding="utf-8") as target:
        for start in range(0, len(cohort), 5_000):
            cohort.iloc[start:start + 5_000].to_json(
                target, orient="records", lines=True, force_ascii=False,
            )
    cohort_tmp.replace(cohort_path)

    manifest_path = args.output_dir / f"manifesto_divisao_seed{SEED}.csv"
    manifest_tmp = manifest_path.with_suffix(".csv.tmp")
    manifest.to_csv(manifest_tmp, index=False)
    manifest_tmp.replace(manifest_path)
    print(
        manifest.groupby("particao").agg(
            notas=("note_id", "size"), pacientes=("subject_id", "nunique"),
        ).to_string()
    )


if __name__ == "__main__":
    main()
