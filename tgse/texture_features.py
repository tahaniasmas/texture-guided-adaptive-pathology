import numpy as np
import cv2
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = 224
PREPROCESSING_VERSION = "he_v2"
TEXTURE_VERSION = "glcm_lbp_gabor_haar_v2"
GLCM_LEVELS = 32
GLCM_DIST = (1, 2)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
LBP_CONFIGS = ((8, 1), (16, 2))
GABOR_FREQS = (0.1, 0.25)
GABOR_THETAS = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
WAVELET_LEVELS = 3
TEX_DIM = 12 + 28 + 16 + 19          # GLCM + LBP + Gabor + Haar

WHITE_THRESHOLD = 215                # pixel "blanc" si min(R,G,B) > seuil
QC_NAMES = ("ok", "white_frac", "blur_var")


# ----------------------------------------------------------------------------------------------
# Pretraitement : conserve le ratio, centre-crop, controle qualite (jamais d'image inventee)
# ----------------------------------------------------------------------------------------------
def _center_crop_square(im, px):
    w, h = im.size
    s = int(min(px, w, h))
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s))


def resize_center_crop(im, size=IMG_SIZE):
    """Redimensionne le plus petit cote a `size` (ratio conserve) puis centre-crop size x size."""
    w, h = im.size
    scale = size / float(min(w, h))
    nw, nh = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
    im = im.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return im.crop((left, top, left + size, top + size))


def reinhard_stats(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    return lab.mean(0), np.maximum(lab.std(0), 5.0)          # plancher : evite d'amplifier les tuiles quasi uniformes


def reinhard_normalize(rgb, tgt_mean, tgt_std):
    """Normalisation de couleur de Reinhard (espace LAB) - experience comparative, pas le defaut."""
    m, s = reinhard_stats(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = (lab - m) / s * np.asarray(tgt_std, np.float32) + np.asarray(tgt_mean, np.float32)
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_pil(im, crop_px=None, stain=None, return_qc=False):
    """PIL / ndarray / chemin -> uint8 (224, 224, 3).
    crop_px : centre-crop carre a l'echelle native AVANT redimensionnement (ex. grandes ROI BRACS).
    stain   : None ou dict(kind='reinhard', mean=[3], std=[3]).
    return_qc : renvoie aussi un vecteur float32 (ok, white_frac, blur_var). blur_var = NaN si l'image native est
                plus petite que 224 px (une tuile agrandie est floue par construction : pas de test de flou)."""
    if isinstance(im, (str, bytes)) or hasattr(im, "__fspath__"):
        im = Image.open(im)
    elif isinstance(im, np.ndarray):
        im = Image.fromarray(im)
    im = im.convert("RGB")
    if crop_px is not None and not (isinstance(crop_px, float) and np.isnan(crop_px)):
        im = _center_crop_square(im, int(crop_px))
    blur = float("nan")
    if min(im.size) >= IMG_SIZE:
        g = cv2.cvtColor(np.asarray(_center_crop_square(im, IMG_SIZE)), cv2.COLOR_RGB2GRAY)
        blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    rgb = np.asarray(resize_center_crop(im, IMG_SIZE), dtype=np.uint8).copy()
    if stain and stain.get("kind") == "reinhard":
        rgb = reinhard_normalize(rgb, stain["mean"], stain["std"])
    if not return_qc:
        return rgb
    white = float((rgb.min(axis=2) > WHITE_THRESHOLD).mean())
    return rgb, np.array([1.0, white, blur], dtype=np.float32)


# ----------------------------------------------------------------------------------------------
# Descripteurs de texture
# ----------------------------------------------------------------------------------------------
def glcm_features(gray):
    q = np.minimum((gray.astype(np.float32) / 256.0 * GLCM_LEVELS).astype(np.uint8), GLCM_LEVELS - 1)
    g = graycomatrix(q, distances=GLCM_DIST, angles=GLCM_ANGLES, levels=GLCM_LEVELS, symmetric=True, normed=True)
    feats = []
    for p in GLCM_PROPS:
        feats.extend(graycoprops(g, p).mean(axis=1).tolist())      # moyenne sur les angles
    return feats


def lbp_features(gray):
    feats = []
    for P, R in LBP_CONFIGS:
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        hist, _ = np.histogram(lbp, bins=np.arange(0, P + 3))
        hist = hist.astype(np.float64)
        hist /= max(hist.sum(), 1.0)
        feats.extend(hist.tolist())
    return feats


def gabor_features(gray):
    g = gray.astype(np.float32) / 255.0
    feats = []
    for f in GABOR_FREQS:
        lam = 1.0 / f
        sigma = 0.56 * lam
        for th in GABOR_THETAS:
            k_re = cv2.getGaborKernel((31, 31), sigma, th, lam, 0.5, 0.0, ktype=cv2.CV_32F)
            k_im = cv2.getGaborKernel((31, 31), sigma, th, lam, 0.5, np.pi / 2, ktype=cv2.CV_32F)
            re, im_ = cv2.filter2D(g, cv2.CV_32F, k_re), cv2.filter2D(g, cv2.CV_32F, k_im)
            mag = np.sqrt(re * re + im_ * im_)
            feats.extend([float(mag.mean()), float(mag.std())])
    return feats


def _haar_dwt2(a):
    a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]
    x00, x01, x10, x11 = a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]
    return (x00 + x01 + x10 + x11) / 2.0, ((x00 + x01 - x10 - x11) / 2.0, (x00 - x01 + x10 - x11) / 2.0,
                                          (x00 - x01 - x10 + x11) / 2.0)


def wavelet_features(gray):
    a = gray.astype(np.float32) / 255.0
    feats = []
    for _ in range(WAVELET_LEVELS):
        a, (h, v, d) = _haar_dwt2(a)
        for s in (h, v, d):
            feats.extend([float(np.mean(np.abs(s))), float(np.std(s))])
    feats.append(float(np.std(a)))
    return feats


def texture_vector(rgb):
    """rgb uint8 (224, 224, 3) -> float32 (TEX_DIM,)."""
    if rgb.shape[0] != IMG_SIZE or rgb.shape[1] != IMG_SIZE:
        rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    v = np.array(glcm_features(gray) + lbp_features(gray) + gabor_features(gray) + wavelet_features(gray), dtype=np.float32)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def texture_feature_names():
    """Noms des TEX_DIM descripteurs, dans l'ordre exact de texture_vector()."""
    n = []
    for p in GLCM_PROPS:
        for d in GLCM_DIST:
            n.append(f"glcm_{p}_d{d}")
    for P, R in LBP_CONFIGS:
        n += [f"lbp_P{P}R{R}_bin{b}" for b in range(P + 2)]
    for f in GABOR_FREQS:
        for ti in range(len(GABOR_THETAS)):
            n += [f"gabor_f{f}_t{ti}_mean", f"gabor_f{f}_t{ti}_std"]
    for lvl in range(1, WAVELET_LEVELS + 1):
        for band in "HVD":
            n += [f"haar_l{lvl}_{band}_absmean", f"haar_l{lvl}_{band}_std"]
    n.append("haar_approx_std")
    assert len(n) == TEX_DIM, (len(n), TEX_DIM)
    return n
