import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import common


def _crop(v):
    """crop_px -> texte stable ('' si absent). Evite astype(str) : avec pandas >= 3, NaN reste NaN et la cle serait vide."""
    return "" if pd.isna(v) else str(int(v))


def keys(df):
    return df["path"].map(str) + "|" + df["crop_px"].map(_crop)


def copy_rows(src_path, dst_path, old_idx, n_new, chunk=20000):
    src = np.load(src_path, mmap_mode="r")
    dst = np.lib.format.open_memmap(dst_path, mode="w+", dtype=src.dtype, shape=(n_new,) + src.shape[1:])
    for i in range(0, len(old_idx), chunk):
        part = src[old_idx[i:i + chunk]]
        dst[i:i + len(part)] = part
    dst.flush()


def main():
    new_mf = common.latest_manifest()
    new_hash = new_mf.stem.replace("manifest_", "")
    new = common.read_manifest(new_mf)
    N = len(new)
    fd_new = common.features_dir(new_hash, N)
    if common.features_complete(fd_new, N, C.BACKBONES):
        print("Les features de ce manifeste sont deja completes : rien a faire."); return
    if any(common.pass_done(fd_new, n) > 0 for n in ["tex"] + list(C.BACKBONES)):
        print("2b_reuse_features.py a deja ete execute (ou l'extraction est commencee) pour ce manifeste. NE LE RELANCEZ PAS : il remettrait "
              "la progression a zero.\nLancez directement : python 2_extract_features.py (il reprend ou il s'est arrete)."); return

    best = None
    best = None

    for mf in Path(C.OUT_DIR).glob("manifest_*.csv"):
        if mf == new_mf:
            continue

        old = common.read_manifest(mf)
        h = mf.stem.replace("manifest_", "")
        n_old = len(old)

        fd_old = None
        avail = []

        # Vérification du cache actuel
        fd_a = common.features_dir(h, n_old)

        if fd_a.exists():
            required = ["tex"] + list(C.BACKBONES)

            complete = all(
                common.pass_done(fd_a, name) >= n_old
                for name in required
            )

            required_files = (
                    ["tex.npy", "qc.npy"]
                    + [f"{name}.npy" for name in C.BACKBONES]
            )

            complete = complete and all(
                (fd_a / name).is_file()
                for name in required_files
            )

            if complete:
                fd_old = fd_a
                avail = list(C.BACKBONES)

        # Vérification de l'ancien format
        if fd_old is None:
            fd_l = common.legacy_features_dir(h, n_old)

            if fd_l.exists() and common.legacy_complete(
                    fd_l, n_old, C.BACKBONES
            ):
                required_files = (
                        ["tex.npy", "qc.npy"]
                        + [f"{name}.npy" for name in C.BACKBONES]
                )

                if all((fd_l / name).is_file() for name in required_files):
                    fd_old = fd_l
                    avail = list(C.BACKBONES)

        if fd_old is None:
            continue

        n_common = int(keys(new).isin(keys(old)).sum())

        if best is None or n_common > best[0]:
            best = (n_common, mf, old, fd_old, avail)

    if best is None:
        sys.exit(
            "ERREUR : aucun cache complet Phikon + Virchow + texture."
        )

    n_common, old_mf, old, fd_old, avail = best



    print("\nVérification réussie :")
    print("Cache source :", old_mf.name)
    print("Images réutilisables :", n_common, "/", N)
    print("Backbones :", avail)
    print("Texture : disponible")
    print("Nouvelles images :", N - n_common)

    # 1) reordonner le nouveau manifeste : images communes d'abord (dans l'ordre de l'ancien), nouvelles images ensuite
    pos = pd.Series(np.arange(len(old)), index=keys(old).values)
    mask = keys(new).isin(pos.index).values
    reused = new[mask].copy()
    reused["_old"] = pos.loc[keys(reused)].values
    reused = reused.sort_values("_old")
    old_idx = reused["_old"].values.astype(int)
    ordered = pd.concat([reused.drop(columns="_old"), new[~mask]], ignore_index=True)
    R = len(reused)
    ordered.to_csv(new_mf, index=False)           # meme nom : l'empreinte du manifeste ne depend pas de l'ordre des lignes

    # 2) copier les features deja calculees pour les images communes
    fd_new.mkdir(parents=True, exist_ok=True)
    for name in ["tex", "qc"] + avail:
        copy_rows(fd_old / f"{name}.npy", fd_new / f"{name}.npy", old_idx, N)
    for name in ["tex"] + avail:
        (fd_new / f"progress_{name}.json").write_text(json.dumps({"done": int(R)}))
    if (fd_old / "stain.json").exists():
        shutil.copy(fd_old / "stain.json", fd_new / "stain.json")
    print(f"Reutilisation depuis {old_mf.name} : {R} images deja extraites ({', '.join(avail)}) ; {N - R} nouvelles images a extraire.")
    print("Lancez maintenant : python 2_extract_features.py")


if __name__ == "__main__":
    main()
