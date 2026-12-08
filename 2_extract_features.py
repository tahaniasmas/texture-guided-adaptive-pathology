import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import config as C
import common
from tgse import dataset_utils as du
from tgse.backbones import EMB_DIMS, extract, load_backbones
from tgse.texture_features import TEX_DIM, preprocess_pil, reinhard_stats, texture_vector


class ManifestDS(Dataset):
    """Defini au niveau du module (necessaire sous Windows pour les workers du DataLoader)."""
    def __init__(self, df, stain, with_texture):
        self.paths, self.crop, self.stain, self.with_texture = df.path.tolist(), df.crop_px.tolist(), stain, with_texture

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            a, qc = preprocess_pil(du.open_image(self.paths[i], "."), crop_px=self.crop[i], stain=self.stain, return_qc=True)
            t = texture_vector(a) if self.with_texture else np.zeros(TEX_DIM, np.float32)
        except Exception:                                 # image corrompue : marquee ok=0, exclue ensuite
            a, qc, t = np.zeros((224, 224, 3), np.uint8), np.array([0.0, np.nan, np.nan], np.float32), np.zeros(TEX_DIM, np.float32)
        return torch.from_numpy(a), torch.from_numpy(t), torch.from_numpy(qc)


def open_arr(path, shape, dtype):
    return np.lib.format.open_memmap(path, mode=("r+" if Path(path).exists() else "w+"), dtype=dtype, shape=shape)


def main():
    meta, mh = common.load_manifest()
    N = len(meta)
    if not torch.cuda.is_available():
        if getattr(C, "REQUIRE_GPU", True):
            sys.exit("GPU CUDA introuvable : PyTorch ne voit pas votre carte NVIDIA. Installez la version GPU de PyTorch, "
                     "ou mettez REQUIRE_GPU = False dans config.py pour accepter le processeur (tres lent).")
        device = "cpu"
    else:
        device = "cuda"
    half = bool(getattr(C, "HALF_PRECISION", True)) and device == "cuda"
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0
    print(f"{N} images | {('GPU : ' + torch.cuda.get_device_name(0) + f' ({vram:.1f} Go)') if device == 'cuda' else 'CPU'} | "
          f"modeles : {C.BACKBONES} | fp16 : {half}")
    if device == "cuda" and vram < 4 and "virchow" in C.BACKBONES:
        print("ATTENTION : moins de 4 Go de memoire GPU. Phikon-v2 devrait tenir ; Virchow2 (632 M parametres, ~1,3 Go en fp16) risque de "
              "manquer de memoire. S'il echoue, gardez BACKBONES = ['phikon'] (ou faites Virchow2 sur Colab/Kaggle).")

    cm = common.cache_meta(mh, N)
    fd = common.features_dir(mh, N); fd.mkdir(parents=True, exist_ok=True)
    (fd / "cache_metadata.json").write_text(json.dumps(cm, indent=1))
    stain = None
    if C.STAIN_NORM == "reinhard":
        if (fd / "stain.json").exists():
            stain = json.loads((fd / "stain.json").read_text())
        else:
            sample = meta[meta.split == "train"].sample(min(1500, int((meta.split == "train").sum())), random_state=0)
            ms, ss = [], []
            for u, c in zip(sample.path, sample.crop_px):
                try:
                    m, s = reinhard_stats(preprocess_pil(du.open_image(u, "."), crop_px=c)); ms.append(m); ss.append(s)
                except Exception:
                    pass
            stain = dict(kind="reinhard", mean=np.mean(ms, 0).tolist(), std=np.mean(ss, 0).tolist())
            (fd / "stain.json").write_text(json.dumps(stain))

    tex = open_arr(fd / "tex.npy", (N, TEX_DIM), np.float32)
    qcm = open_arr(fd / "qc.npy", (N, 3), np.float32)

    for b in C.BACKBONES:                                   # une passe par modele
        done = common.pass_done(fd, b)
        if done >= N:
            print(f"[{b}] deja complet"); continue
        with_tex = common.pass_done(fd, "tex") < N          # la texture n'est calculee qu'une seule fois
        arr = open_arr(fd / f"{b}.npy", (N, EMB_DIMS[b]), np.float16)
        print(f"\n=== Passe '{b}' : reprise a l'image {done}/{N} ({'avec' if with_tex else 'sans'} texture) ===")
        bb = load_backbones(device, C.HF_TOKEN, names=(b,), half=half)
        bs, CH = (C.EXTRACT_BATCH if device == "cuda" else 8), 2048
        if device == "cuda" and vram < 4:
            bs = min(bs, 8)
        pbar = tqdm(total=N, initial=done, desc=f"Extraction {b}")
        while done < N:
            end = min(N, done + CH); sub = meta.iloc[done:end]
            while True:
                try:
                    dl = DataLoader(ManifestDS(sub, stain, with_tex), batch_size=bs, shuffle=False, num_workers=C.NUM_WORKERS,
                                    pin_memory=(device == "cuda"))
                    pos = done
                    for xb, tb, qb in dl:
                        e = extract(bb, xb, device, use_amp=C.USE_AMP); n = len(xb)
                        arr[pos:pos + n] = e[b].numpy().astype(np.float16)
                        if with_tex:
                            tex[pos:pos + n] = tb.numpy(); qcm[pos:pos + n] = qb.numpy()
                        pos += n
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs <= 2:
                        raise
                    bs = max(2, bs // 2); print(f"Memoire GPU insuffisante -> batch = {bs}")
            arr.flush()
            if with_tex:
                tex.flush(); qcm.flush()
            pbar.update(end - done); done = end
            (fd / f"progress_{b}.json").write_text(json.dumps({"done": done}))
            if with_tex:
                (fd / "progress_tex.json").write_text(json.dumps({"done": done}))
        pbar.close()
        del bb, arr
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()                         # libere la memoire GPU avant le modele suivant

    (fd / "progress.json").write_text(json.dumps({"done": N, "backbones": list(C.BACKBONES)}))
    qc = np.load(fd / "qc.npy")
    print(f"\nTermine. Images illisibles : {int((qc[:, 0] != 1).sum())} / {N}. Cache : {fd}")


if __name__ == "__main__":
    main()
