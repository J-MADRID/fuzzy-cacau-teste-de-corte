import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # permite importar src/
import cv2
import numpy as np
from pathlib import Path
from src.image_processor import segment_bean

def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

def _linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)

def despill_green(image_bgr, mask, lam=0.5, luma_restore=0.7):
    m = (mask > 0).astype(np.float32)
    lin = _srgb_to_linear(image_bgr.astype(np.float32) / 255.0)
    B, G, R = cv2.split(lin)
    hi, lo = np.maximum(R, B), np.minimum(R, B)
    g_lim = lam * hi + (1.0 - lam) * lo
    eps = np.maximum(G - g_lim, 0.0) * m
    
    num = cv2.GaussianBlur(eps, (0, 0), 1.5)
    den = cv2.GaussianBlur(m, (0, 0), 1.5)
    eps = np.where(m > 0, num / np.maximum(den, 1e-6), 0.0)

    G2 = np.maximum(G - eps, np.minimum(G, lo))
    out = cv2.merge([B, G2, R])

    if luma_restore > 0:
        y0 = 0.0722 * B + 0.7152 * G + 0.2126 * R
        y1 = 0.0722 * out[..., 0] + 0.7152 * out[..., 1] + 0.2126 * out[..., 2]
        k = (y0 / np.maximum(y1, 1e-6)) ** luma_restore
        out = out * k[..., None]

    out = (_linear_to_srgb(out) * 255.0 + 0.5).astype(np.uint8)
    out[m == 0] = 255 # Fondo Blanco
    return out

# --- RUTAS ---
RUTA_ENTRADA = Path("data/original")  # pastas das classes do dataset original
RUTA_SALIDA = Path("data/dataset_limpio")

clases = [
    "Compartmentalized_Brown", "Plated_Brown", "Compartmentalized_Purple", "Plated_Purple",
    "Compartmentalized_Slaty", "Plated_Slaty", "Compartmentalized_PartiallyPurple", "Plated_PartiallyPurple"
]

print("🧹 Limpiando dataset...")
for clase in clases:
    carpeta_in = RUTA_ENTRADA / clase
    carpeta_out = RUTA_SALIDA / clase
    carpeta_out.mkdir(parents=True, exist_ok=True)
    
    imagenes = list(carpeta_in.glob("*.[jJ][pP][gG]"))
    print(f"  -> Procesando {clase} ({len(imagenes)} imágenes)...")
    
    for img_path in imagenes:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None: continue
        mask = segment_bean(img_bgr)
        img_limpia = despill_green(img_bgr, mask, lam=0.5, luma_restore=0.7)
        cv2.imwrite(str(carpeta_out / img_path.name), img_limpia)

print("✅ Dataset limpio guardado en:", RUTA_SALIDA)