
import hashlib
import json
from pathlib import Path

import pandas as pd

import config as C
from tgse import dataset_utils as du
from tgse.texture_features import PREPROCESSING_VERSION, TEXTURE_VERSION

BACKBONE_IDS = {"phikon": "owkin/phikon-v2", "virchow": "paige-ai/Virchow2"}


def latest_manifest():
    files = sorted(Path(C.OUT_DIR).glob("manifest_*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError("Aucun manifeste : lancez d'abord 1_build_dataset.py")
    return files[-1]


def read_manifest(path):
    """Lecture robuste : patient_id melange des nombres (IDC) et du texte (BreakHis) -> toujours du texte."""
    return pd.read_csv(path, dtype={"patient_id": str, "slide_id": str, "group": str}, low_memory=False)


def load_manifest():
    mf = latest_manifest()
    return read_manifest(mf), mf.stem.replace("manifest_", "")


def cache_meta(manifest_hash, n):
    return {"cache_version": C.CACHE_VERSION, "img_size": C.IMG_SIZE, "backbones_available": sorted(BACKBONE_IDS.values()),
            "texture_version": TEXTURE_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION + ("_reinhard" if C.STAIN_NORM == "reinhard" else ""),
            "dataset_manifest_hash": manifest_hash, "n_images": int(n)}


def cache_key(cm):
    return hashlib.md5(json.dumps(cm, sort_keys=True).encode()).hexdigest()[:12]


def features_dir(manifest_hash, n):
    return Path(C.OUT_DIR) / f"features_{cache_key(cache_meta(manifest_hash, n))}"


def pass_done(fd, name):
    """Nombre d'images deja traitees pour 'phikon', 'virchow' ou 'tex' (fichier progress_<nom>.json)."""
    f = Path(fd) / f"progress_{name}.json"
    return json.loads(f.read_text())["done"] if f.exists() else 0


def features_complete(fd, n, backbones):
    """True si la texture et tous les modeles demandes sont extraits pour les n images."""
    return pass_done(fd, "tex") >= n and all(pass_done(fd, b) >= n for b in backbones)


# ---- Compatibilite : ancien format de cache (avant la mise a jour GPU) ----
def legacy_cache_meta(manifest_hash, n):
    """Ancien format : la liste des modeles faisait partie de la cle et un seul progress.json suivait l'extraction."""
    return {"cache_version": C.CACHE_VERSION, "img_size": C.IMG_SIZE, "backbones": [BACKBONE_IDS[b] for b in C.BACKBONES],
            "texture_version": TEXTURE_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION + ("_reinhard" if C.STAIN_NORM == "reinhard" else ""),
            "dataset_manifest_hash": manifest_hash, "n_images": int(n)}


def legacy_features_dir(manifest_hash, n):
    return Path(C.OUT_DIR) / f"features_{cache_key(legacy_cache_meta(manifest_hash, n))}"


def legacy_complete(fd, n, backbones):
    fd = Path(fd); p = fd / "progress.json"
    if not p.exists() or json.loads(p.read_text()).get("done", 0) < n:
        return False
    return all((fd / f"{b}.npy").exists() for b in list(backbones) + ["tex", "qc"])
