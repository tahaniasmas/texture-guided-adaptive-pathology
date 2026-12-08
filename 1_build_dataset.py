import re
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

import config as C
from tgse import dataset_utils as du

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
LC_CLASSES = {"lung_aca", "lung_n", "lung_scc", "colon_aca", "colon_n"}
LC_GROUPS_URL = "https://raw.githubusercontent.com/GeorgeBatch/LC25000-clean/main/kaggle/lc25000_image_groups.csv"


def is_img(name):
    return Path(name).suffix.lower() in IMG_EXT


def list_entries(path):
    """-> liste de (nom_relatif, uri) pour un DOSSIER ou un fichier .zip (lu sans decompression)."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        return [(n, f"zip::{p.as_posix()}::{n}") for n in names]
    if p.is_dir():
        return [(f.relative_to(p).as_posix(), f.as_posix()) for f in p.rglob("*") if f.is_file() and "__MACOSX" not in str(f)]
    raise FileNotFoundError(f"introuvable : {path}")


# ------------------------------- Adaptateurs : un par source, avec ses vrais identifiants -------------------------------
def adapter_idc(path):
    rows = []
    for name, uri in list_entries(path):
        parts = name.split("/")
        if len(parts) < 3 or not is_img(name):
            continue
        cls, patient = parts[-2], parts[-3]
        if cls in ("0", "1") and patient.isdigit():
            rows.append(du.make_row(uri, "breast", "breast_idc", "IDC_positive" if cls == "1" else "IDC_negative",
                                    "breast_histopathology", "patient", patient_id=patient))
    if not rows:
        raise RuntimeError("structure inattendue (attendu : <patient>/<0|1>/*.png)")
    return rows


def adapter_breakhis(path):
    p = Path(path)
    if p.is_file() and p.name.endswith((".tar.gz", ".tgz")):
        target = Path(C.WORK_DIR) / "breakhis"
        if not (target.exists() and any(target.rglob("*.png"))):
            target.mkdir(parents=True, exist_ok=True)
            print("  extraction de BreaKHis (une seule fois) ...")
            with tarfile.open(p) as tf:
                try:
                    tf.extractall(target, filter="data")
                except TypeError:
                    tf.extractall(target)
        p = target
    rows = []
    for name, uri in list_entries(p):
        info = du.parse_breakhis_name(Path(name).name)
        if info:
            rows.append(du.make_row(uri, "breast", "breast_breakhis", info["label"], "breakhis", "patient",
                                    patient_id=info["patient_id"], magnification=info["magnification"]))
    if not rows:
        raise RuntimeError("aucune image BreakHis reconnue (noms attendus : SOB_B_TA-14-4659-40-001.png)")
    return rows

import h5py
import numpy as np
from pathlib import Path

PCAM_FILES = {
    "training": (
        "training_split.h5",
        "camelyonpatch_level_2_split_train_y.h5",
        "train"
    ),
    "validation": (
        "validation_split.h5",
        "camelyonpatch_level_2_split_valid_y.h5",
        "val"
    ),
    "test": (
        "test_split.h5",
        "camelyonpatch_level_2_split_test_y.h5",
        "test"
    )
}


def adapter_pcam(path):
    """
    PCam adapter.
    References HDF5 images by file path and sample index.
    Preserves official train/validation/test splits.
    """

    root = Path(path)
    rows = []

    for split_name, (image_name, label_name, split) in PCAM_FILES.items():

        image_path = root / image_name
        label_path = root / label_name

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        with h5py.File(image_path, "r") as fx, \
             h5py.File(label_path, "r") as fy:

            if "x" not in fx or "y" not in fy:
                raise RuntimeError(f"Invalid PCam files: {split_name}")

            images = fx["x"]
            labels = fy["y"]

            if len(images) != len(labels):
                raise RuntimeError(
                    f"Image-label mismatch in {split_name}"
                )

            y = np.asarray(labels[:]).reshape(-1)

            if not set(np.unique(y)).issubset({0, 1}):
                raise RuntimeError("Unexpected PCam labels")

            print(
                f"PCam {split_name}: "
                f"{len(images)} images | "
                f"labels={np.bincount(y, minlength=2).tolist()}"
            )

            for i, label in enumerate(y):

                label_name_value = (
                    "metastatic" if int(label) == 1
                    else "negative"
                )

                uri = f"h5::{image_path.resolve()}::{i}"

                row = du.make_row(
                    uri,
                    "lymph_node",
                    "lymph_pcam",
                    label_name_value,
                    "pcam",
                    "official",
                )

                # Preserve official split.
                row["split"] = split
                row["patient_id"] = None
                row["group"] = None
                row["split_policy"] = "official"

                rows.append(row)

    if len(rows) != 327680:
        raise RuntimeError(
            f"Unexpected PCam total: {len(rows)}"
        )

    return rows

def adapter_nct(path, external, source):
    rows = []
    for name, uri in list_entries(path):
        if is_img(name) and len(name.split("/")) >= 2:
            rows.append(du.make_row(uri, "colon", "colon_nct_crc", name.split("/")[-2], source, "official_train_ext_test",
                                    external=external, magnification="0.5 mpp"))
    if not rows:
        raise RuntimeError("aucune image trouvee (attendu : <classe>/*.tif)")
    return rows


def adapter_folder(path, domain, task, source, level):
    rows = []
    for name, uri in list_entries(path):
        parts = name.split("/")
        if is_img(name) and len(parts) > level:
            rows.append(du.make_row(uri, domain, task, parts[-1 - level], source, "exploratory_random"))
    if not rows:
        raise RuntimeError("aucune image trouvee")
    return rows


SOURCES = [   # (cle config, fonction, verify_labels, nom de source)
    ("idc", lambda p: adapter_idc(p), False, "breast_histopathology"),
    ("breakhis", lambda p: adapter_breakhis(p), False, "breakhis"),
    ("PCAM", lambda p: adapter_pcam(p), False, "PCAM"),
    ("nct_crc", lambda p: adapter_nct(p, False, "nct_crc"), False, "nct_crc"),
    ("crc_val", lambda p: adapter_nct(p, True, "crc_val"), False, "crc_val"),
    ("stomach", lambda p: adapter_folder(p, "stomach", "stomach_gchtid", "gastric", C.LABEL_LEVEL.get("stomach", 1)), True, "gastric"),
    ("oral", lambda p: adapter_folder(p, "oral", "oral_oscc", "oral", C.LABEL_LEVEL.get("oral", 1)), True, "oral"),
]


def confirm_labels(source, rows):
    table = pd.Series([r["label_name"] for r in rows]).value_counts()
    print(f"\n=== CLASSES de la source '{source}' : verifiez qu'elles ont un sens ===")
    print(table.to_string())
    if source in C.CONFIRMED_LABEL_SOURCES:
        return True
    if sys.stdin is not None and sys.stdin.isatty():
        return input(f"Ces classes sont-elles correctes pour '{source}' ? (o/n) ").strip().lower().startswith("o")
    print(f"-> '{source}' EXCLUE (non confirmee). Ajoutez-la a CONFIRMED_LABEL_SOURCES dans config.py puis relancez.")
    return False


def export_merged(meta, out_dir):
    """Copie physique de la dataset fusionnee : <out>/<organe>/<tache>/<split>/<classe>/<n>_<fichier>."""
    out_dir = Path(out_dir)
    zips = {}
    for i, r in enumerate(meta.itertuples()):
        name = Path(str(r.path).split("::")[-1]).name
        dst = out_dir / r.domain / r.task / r.split / r.label_name / f"{i:07d}_{name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if str(r.path).startswith("zip::"):
            _, arch, member = r.path.split("::", 2)
            zf = zips.setdefault(arch, zipfile.ZipFile(arch))
            dst.write_bytes(zf.read(member))
        else:
            dst.write_bytes(Path(r.path).read_bytes())
    print("Dataset fusionnee copiee dans", out_dir)


def main():
    Path(C.OUT_DIR).mkdir(parents=True, exist_ok=True); Path(C.WORK_DIR).mkdir(parents=True, exist_ok=True)
    rows_all, status = [], {}
    for key, fn, verify, source in SOURCES:
        path = C.PATHS.get(key)
        if not path:
            status[key] = "ignore (chemin non renseigne dans config.PATHS)"; continue
        try:
            rows = fn(path)
        except Exception as e:
            status[key] = f"ECHEC : {str(e)[:400]}"; continue
        if verify and not confirm_labels(source, rows):
            status[key] = "EXCLUE (classes non confirmees)"; continue
        rows_all += rows; status[key] = f"OK ({len(rows)} images)"
    print("\n=== Etat des sources ===")
    for k, v in status.items():
        print(f"[{k}] {v}")
    if not rows_all:
        sys.exit("Aucune image trouvee : verifiez les chemins dans config.py")

    # Construire le manifeste brut
    meta_raw = du.to_frame(rows_all)

    # Examiner IDC avant deduplication
    idc_raw = meta_raw[meta_raw["task"] == "breast_idc"]

    print("\n===== IDC AVANT DEDUPLICATION =====")
    print("Nombre de lignes :", len(idc_raw))
    print("Patients :", idc_raw["patient_id"].nunique())

    # Appliquer la deduplication existante
    # Deduplicate ordinary datasets, but preserve every official PCam sample.
    pcam_raw = meta_raw[meta_raw["task"] == "lymph_pcam"].copy()
    other_raw = meta_raw[meta_raw["task"] != "lymph_pcam"].copy()

    meta = pd.concat(
        [du.dedupe(other_raw), pcam_raw],
        ignore_index=True
    )

    # Examiner IDC après deduplication
    idc_clean = meta[meta["task"] == "breast_idc"]

    print("\n===== IDC APRES DEDUPLICATION =====")
    print("Nombre de lignes :", len(idc_clean))
    print("Patients :", idc_clean["patient_id"].nunique())
    print("Chemins dupliqués :", idc_clean["path"].duplicated().sum())

    print("\nRépartition des classes :")
    print(idc_clean["label_name"].value_counts())

    print("\n===== FIN DE VERIFICATION =====")

    if not C.ALLOW_EXPLORATORY:
        meta = meta[meta.split_policy != "exploratory_random"].reset_index(drop=True)
    meta, msgs = du.drop_small_classes(meta, C.MIN_PER_CLASS)
    for m in msgs:
        print(m)
    nun = meta.groupby("task")["label_name"].nunique()
    for t in nun[nun < 2].index:
        print(f"TACHE EXCLUE (moins de 2 classes apres filtrage) : {t}")
    meta = meta[~meta.task.isin(nun[nun < 2].index)].reset_index(drop=True)
    print("\n=== Manifeste (avant split) ===")
    print(du.validate_manifest(meta).to_string())

    meta, split_errors = du.assign_splits(meta, seed=C.SPLIT_SEED)
    for t, e in split_errors.items():
        print(f"\nTACHE EXCLUE : {t}\n   raison : {e}")
    audit = du.leakage_audit(meta)
    print("\n=== Audit de fuite (recouvrements doivent etre 0) ===")
    print(audit.to_string())
    assert (audit["patient_id_overlap"].fillna(0) == 0).all() and (audit["group_overlap"].fillna(0) == 0).all(), "FUITE detectee"

    pcam = meta[meta["task"] == "lymph_pcam"].copy()
    other = meta[meta["task"] != "lymph_pcam"].copy()

    other = du.cap_per_class(
        other,
        dict(
            train=C.MAX_TRAIN_PER_CLASS,
            val=C.MAX_VAL_PER_CLASS,
            test=C.MAX_TEST_PER_CLASS
        ),
        seed=C.SPLIT_SEED
    )

    meta = pd.concat([other, pcam], ignore_index=True)
    ncls = meta.groupby("task")["label_name"].nunique()
    for (t, sp), g in meta.groupby(["task", "split"]):
        assert g["label_name"].nunique() == ncls[t], f"{t}/{sp} : une classe manque apres plafonnement"

    organs, tasks = du.build_label_maps(meta)
    meta["organ_id"] = meta["domain"].map({o: i for i, o in enumerate(organs)})
    meta["label_id"] = [tasks[t]["classes"].index(l) for t, l in zip(meta.task, meta.label_name)]
    quality = {t: ("clean" if g.split_policy.iloc[0] in du.CLEAN_TEST_POLICIES else "exploratory") for t, g in meta.groupby("task")}
    mh = du.manifest_hash(meta)
    out = Path(C.OUT_DIR) / f"manifest_{mh}.csv"
    meta.to_csv(out, index=False)

    print("\n=== Effectifs finaux (images) par tache, source et split ===")
    print(meta.groupby(["domain", "task", "source", "split"]).size().unstack(fill_value=0).to_string())
    print("\nOrganes :", organs)
    print("Qualite du test par tache :", quality)
    print("Manifeste ecrit :", out)
    print("Les taches 'exploratory' ont un split aleatoire sans identifiant : leurs scores sont optimistes.")
    if len(organs) < 2:
        sys.exit("Il faut au moins 2 organes : corrigez les sources en ECHEC / EXCLUE ci-dessus.")
    if C.EXPORT_MERGED_DIR:
        export_merged(meta, C.EXPORT_MERGED_DIR)


if __name__ == "__main__":
    main()
