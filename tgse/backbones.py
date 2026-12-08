import os
import torch

PHIKON_ID = "owkin/phikon-v2"
VIRCHOW_ID = "paige-ai/Virchow2"
EMB_DIMS = {"phikon": 1024, "virchow": 2560}
# Pretraitement : on fournit a chaque modele une image 224x224 (meme champ de vue pour les deux experts et pour la
# texture) et on applique SA normalisation officielle (moyenne/ecart-type lus dans sa config).


def load_backbones(device="cuda", token=None, names=("phikon", "virchow"), half=False):
    """device : 'cuda' / 'cpu', ou dict {nom: peripherique} (ex. {'phikon': 'cuda', 'virchow': 'cpu'} sur un petit GPU).
    half=True : poids en fp16 sur GPU (moitie de memoire), indispensable sur un GPU de ~2 Go. Jamais en fp16 sur CPU."""
    if token:
        os.environ["HF_TOKEN"] = token
    dev_of = (lambda n: device[n]) if isinstance(device, dict) else (lambda n: device)
    bb = {}
    if "phikon" in names:
        from transformers import AutoImageProcessor, AutoModel
        dev = dev_of("phikon")
        proc = AutoImageProcessor.from_pretrained(PHIKON_ID, token=token)
        m = AutoModel.from_pretrained(PHIKON_ID, token=token)
        m = (m.half() if (half and str(dev).startswith("cuda")) else m).to(dev).eval()
        bb["phikon"] = {"model": m, "mean": [float(x) for x in proc.image_mean],
                        "std": [float(x) for x in proc.image_std], "device": dev}
    if "virchow" in names:
        import timm
        from timm.layers import SwiGLUPacked
        from timm.data import resolve_data_config
        dev = dev_of("virchow")
        m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                              mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
        cfg = resolve_data_config(m.pretrained_cfg, model=m)
        m = (m.half() if (half and str(dev).startswith("cuda")) else m).to(dev).eval()
        bb["virchow"] = {"model": m, "mean": [float(x) for x in cfg["mean"]],
                         "std": [float(x) for x in cfg["std"]], "device": dev}
    for info in bb.values():
        for p in info["model"].parameters():
            p.requires_grad_(False)
    return bb


@torch.inference_mode()
def extract(bb, x_uint8, device="cuda", use_amp=True):
    """x_uint8 : tenseur (B, 224, 224, 3) uint8 -> dict nom -> (B, D) float32 (CPU).
    Chaque modele utilise son propre peripherique (info['device']) s'il est renseigne."""
    out = {}
    for name, info in bb.items():
        dev = info.get("device", device)
        x = x_uint8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor(info["mean"], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(info["std"], device=x.device).view(1, 3, 1, 1)
        xi = (x - mean) / std
        if next(info["model"].parameters()).dtype == torch.float16:
            xi = xi.half()
        amp = bool(use_amp) and str(dev).startswith("cuda")
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            if name == "phikon":
                h = info["model"](pixel_values=xi).last_hidden_state[:, 0]          # CLS -> 1024
            else:
                o = info["model"](xi)                                                 # (B, 1+4+256, 1280)
                n_patch = (xi.shape[-1] // 14) ** 2
                pre = o.shape[1] - n_patch                                            # CLS + 4 registres = 5
                h = torch.cat([o[:, 0], o[:, pre:].mean(1)], dim=-1)                  # CLS + moyenne patchs -> 2560
        if h.shape[-1] != EMB_DIMS[name]:
            raise RuntimeError(f"dimension d'embedding inattendue pour {name}: {h.shape[-1]} != {EMB_DIMS[name]}")
        out[name] = h.float().cpu()
    return out
