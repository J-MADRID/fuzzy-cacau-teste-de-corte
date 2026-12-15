import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # permite importar src/
"""
Pipeline completo de despill verde para amêndoas de cacau.

1. Segmenta cada imagen UNA vez y aplica el despill para cada lambda del barrido.
2. Extrae (L*, a*, b*) medianos del núcleo de la amêndoa, directamente en memoria
   (sin re-segmentar ni pasar por JPEG).
3. Guarda el dataset limpio (PNG sin pérdida + máscara) para un lambda elegido.
4. Calcula: razón de Fisher, d de Cohen por pares y validación cruzada con LDA,
   para cada lambda y para las imágenes originales como línea base.

Flujo recomendado (de menos a más):
    # 1) PRUEBA: 20 imágenes al azar por clase, barrido de lambda, NO escribe imágenes
    python despill_pipeline.py

    # 2) Más muestras si hace falta confirmar (p. ej. 60 por clase), sigue sin escribir
    python despill_pipeline.py --max-por-clase 60

    # 3) Reanalizar el CSV de la prueba sin reprocesar imágenes
    python despill_pipeline.py --solo-analisis

    # 4) FINAL: dataset completo con el lambda ya decidido, ahora sí escribe PNG + máscaras
    python despill_pipeline.py --todo --guardar --lams 0.5

Requisitos: pip install opencv-python numpy scikit-image pandas scikit-learn matplotlib
"""
import argparse
import random
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.color import rgb2lab
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.image_processor import segment_bean

# =====================================================================
# CONFIGURACIÓN
# =====================================================================
RUTA_ENTRADA = Path("data/original")  # pastas das classes do dataset original
RUTA_SALIDA = Path("data/dataset_limpio_lam05_luma07")
SEMILLA = 0                        # muestreo reproducible en el modo prueba

CLASES = [
    "Compartmentalized_Brown", "Plated_Brown",
    "Compartmentalized_Purple", "Plated_Purple",
    "Compartmentalized_Slaty", "Plated_Slaty",
    "Compartmentalized_PartiallyPurple", "Plated_PartiallyPurple",
]

LAMS_DEFECTO = [0.2, 0.3, 0.4, 0.5, 0.6]   # barrido de lambda por defecto
LUMA_RESTORE = 0.7
SIGMA_SUAVIZADO = 1.5
EROSION_PX = 3                     # quita el borde mezclado con el fondo verde
L_RANGO = (8, 92)                  # descarta sombras muy profundas y brillos saturados


# =====================================================================
# DESPILL
# =====================================================================
def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def despill_green(image_bgr, mask, lam=0.5, luma_restore=0.7,
                  smooth_sigma=1.5, bg_value=255):
    """Elimina el spill verde por restricción de gamut (en RGB lineal)."""
    m = (mask > 0).astype(np.float32)
    lin = _srgb_to_linear(image_bgr.astype(np.float32) / 255.0)
    B, G, R = cv2.split(lin)

    hi, lo = np.maximum(R, B), np.minimum(R, B)
    g_lim = lam * hi + (1.0 - lam) * lo
    eps = np.maximum(G - g_lim, 0.0) * m

    if smooth_sigma > 0:
        num = cv2.GaussianBlur(eps, (0, 0), smooth_sigma)
        den = cv2.GaussianBlur(m, (0, 0), smooth_sigma)
        eps = np.where(m > 0, num / np.maximum(den, 1e-6), 0.0)

    G2 = np.maximum(G - eps, np.minimum(G, lo))
    out = cv2.merge([B, G2, R])

    if luma_restore > 0:
        y0 = 0.0722 * B + 0.7152 * G + 0.2126 * R
        y1 = 0.0722 * out[..., 0] + 0.7152 * out[..., 1] + 0.2126 * out[..., 2]
        k = (y0 / np.maximum(y1, 1e-6)) ** luma_restore
        out = out * k[..., None]

    out = (_linear_to_srgb(out) * 255.0 + 0.5).astype(np.uint8)
    out[m == 0] = bg_value
    return out


# =====================================================================
# RASGOS DE COLOR
# =====================================================================
def lab_median(image_bgr, core):
    """Mediana de (L*, a*, b*) en los píxeles del núcleo (máscara booleana)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    px = rgb[core].reshape(-1, 1, 3)
    lab = rgb2lab(px).reshape(-1, 3)
    lab = lab[(lab[:, 0] > L_RANGO[0]) & (lab[:, 0] < L_RANGO[1])]
    if len(lab) == 0:
        return None
    return np.median(lab, axis=0)  # [L, a, b]


# =====================================================================
# PROCESAMIENTO DEL DATASET
# =====================================================================
def procesar_dataset(csv_path, max_por_clase=None, lams=None, guardar=False, lam_guardar=0.5):
    lams = lams or LAMS_DEFECTO
    rng = random.Random(SEMILLA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EROSION_PX + 1,) * 2)
    filas, fallidas = [], []

    for clase in CLASES:
        carpeta_in = RUTA_ENTRADA / clase
        imagenes = sorted(carpeta_in.glob("*.[jJ][pP][gG]"))
        if max_por_clase and len(imagenes) > max_por_clase:
            imagenes = sorted(rng.sample(imagenes, max_por_clase))   # al azar, no las primeras
        if not imagenes:
            print(f"[AVISO] Sin imágenes en {clase}")
            continue

        forma, tipo = clase.split("_", 1)
        out_img = RUTA_SALIDA / clase
        out_msk = RUTA_SALIDA / "_masks" / clase
        if guardar:
            out_img.mkdir(parents=True, exist_ok=True)
            out_msk.mkdir(parents=True, exist_ok=True)

        print(f"Procesando {clase} ({len(imagenes)} imágenes)...")
        for p in imagenes:
            img = cv2.imread(str(p))
            if img is None:
                fallidas.append((clase, p.name, "no se pudo leer"))
                continue

            mask = segment_bean(img)
            mask = ((mask > 0).astype(np.uint8)) * 255
            core = cv2.erode(mask, k) > 0
            if not core.any():
                fallidas.append((clase, p.name, "máscara vacía tras erosión"))
                continue

            base = dict(clase=clase, forma=forma, tipo=tipo, archivo=p.name)

            # Línea base: imagen original
            st = lab_median(img, core)
            if st is not None:
                filas.append({**base, "lam": "orig", "L": st[0], "a": st[1], "b": st[2]})

            # Barrido de lambda
            for lam in lams:
                limpia = despill_green(img, mask, lam=lam, luma_restore=LUMA_RESTORE,
                                       smooth_sigma=SIGMA_SUAVIZADO)
                st = lab_median(limpia, core)
                if st is None:
                    fallidas.append((clase, p.name, f"sin píxeles válidos (lam={lam})"))
                    continue
                filas.append({**base, "lam": str(lam), "L": st[0], "a": st[1], "b": st[2]})

                if guardar and lam == lam_guardar:
                    cv2.imwrite(str(out_img / f"{p.stem}.png"), limpia)       # sin pérdida
                    cv2.imwrite(str(out_msk / f"{p.stem}_mask.png"), mask)

    df = pd.DataFrame(filas)
    df["C"] = np.hypot(df["a"], df["b"])
    df.to_csv(csv_path, index=False)
    print(f"\nRasgos guardados en {csv_path} ({len(df)} filas)")
    if guardar:
        print(f"Dataset limpio (lam={lam_guardar}) en {RUTA_SALIDA.resolve()}")
    else:
        print("Modo prueba: NO se escribieron imágenes.")
    if fallidas:
        print(f"[AVISO] {len(fallidas)} casos con problemas:")
        for f in fallidas[:20]:
            print("   ", f)
    return df


# =====================================================================
# ANÁLISIS DE SEPARABILIDAD
# =====================================================================
def fisher_ratio(df, feat, grupo):
    g = df.groupby(grupo)[feat]
    mu, var, n = g.mean(), g.var(ddof=1), g.size()
    k = len(mu)
    between = (n * (mu - df[feat].mean()) ** 2).sum() / (k - 1)
    within = (var * (n - 1)).sum() / (n.sum() - k)
    return between / within


def cohen_d(x, y):
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return (x.mean() - y.mean()) / sp


def orden_lam(valores):
    return sorted(valores, key=lambda v: -1 if v == "orig" else float(v))


def analizar(df):
    lams = orden_lam(df["lam"].unique())
    feats = ["L", "a", "b", "C"]

    # ---- 1) Fisher por tipo de color (4 grupos) ----
    print("\n" + "=" * 70)
    print("RAZÓN DE FISHER por tipo de color (Brown/Purple/Slaty/PartiallyPurple)")
    print("(Hue omitido: es una variable circular, la media aritmética no es válida)")
    print("=" * 70)
    tab = pd.DataFrame({lam: {f: fisher_ratio(df[df.lam == lam], f, "tipo") for f in feats}
                        for lam in lams}).T
    print(tab.round(2).to_string())

    # ---- 2) d de Cohen por pares de tipo ----
    print("\n" + "=" * 70)
    print("d DE COHEN POR PARES (|d| > 0.8 = separación grande)")
    print("=" * 70)
    tipos = sorted(df["tipo"].unique())
    filas = []
    for lam in lams:
        d_l = df[df.lam == lam]
        for f in ["L", "a", "b"]:
            fila = {"lam": lam, "rasgo": f}
            for t1, t2 in combinations(tipos, 2):
                fila[f"{t1[:6]} vs {t2[:6]}"] = cohen_d(d_l.loc[d_l.tipo == t1, f],
                                                        d_l.loc[d_l.tipo == t2, f])
            filas.append(fila)
    print(pd.DataFrame(filas).round(2).to_string(index=False))

    # ---- 3) Validación cruzada con LDA ----
    print("\n" + "=" * 70)
    print("VALIDACIÓN CRUZADA 5-fold, LDA sobre (L*, a*, b*)")
    print("=" * 70)
    modelo = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    res = []
    for lam in lams:
        d_l = df[df.lam == lam]
        fila = {"lam": lam}
        for nombre, col in [("4 tipos", "tipo"), ("8 clases", "clase")]:
            y = d_l[col].values
            n_min = pd.Series(y).value_counts().min()
            cv = StratifiedKFold(n_splits=min(5, n_min), shuffle=True, random_state=0)
            sc = cross_val_score(modelo, d_l[["L", "a", "b"]].values, y, cv=cv)
            fila[f"acc {nombre}"] = f"{sc.mean():.3f} ± {sc.std():.3f}"
        res.append(fila)
    print(pd.DataFrame(res).to_string(index=False))
    print("\nOjo: 'orig' puede dar una exactitud alta por razones equivocadas")
    print("(el spill también depende de la clase). Lo útil es comparar entre lambdas.")

    # ---- 4) Medias ± desviación por tipo ----
    print("\n" + "=" * 70)
    print("MEDIA ± DESV. por tipo y lambda")
    print("=" * 70)
    resumen = (df.groupby(["lam", "tipo"])[["L", "a", "b"]]
                 .agg(["mean", "std"]).round(1))
    print(resumen.to_string())

    # ---- 5) Gráfico a*-b* ----
    ncol = min(len(lams), 4)
    nfil = int(np.ceil(len(lams) / ncol))
    fig, axs = plt.subplots(nfil, ncol, figsize=(4.5 * ncol, 4.2 * nfil), squeeze=False)
    colores = dict(zip(tipos, ["tab:brown", "tab:orange", "tab:purple", "tab:gray"]))
    for ax, lam in zip(axs.ravel(), lams):
        d_l = df[df.lam == lam]
        for t in tipos:
            s = d_l[d_l.tipo == t]
            ax.scatter(s["a"], s["b"], s=12, alpha=0.6, c=colores[t], label=t)
        ax.set_title(f"lam = {lam}")
        ax.set_xlabel("a*")
        ax.set_ylabel("b*")
        ax.axvline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
    axs.ravel()[0].legend(fontsize=7)
    for ax in axs.ravel()[len(lams):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("dispersion_ab_por_lambda.png", dpi=200)
    print("\nGráfico guardado: dispersion_ab_por_lambda.png")


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-por-clase", type=int, default=20,
                    help="imágenes al azar por clase (defecto 20 = modo prueba)")
    ap.add_argument("--todo", action="store_true",
                    help="usa TODAS las imágenes de cada clase")
    ap.add_argument("--lams", type=float, nargs="+", default=None,
                    help="lambdas a evaluar (defecto: barrido 0.2-0.6)")
    ap.add_argument("--guardar", action="store_true",
                    help="escribe el dataset limpio (PNG + máscaras). Sin esta bandera NO escribe imágenes")
    ap.add_argument("--lam-guardar", type=float, default=0.5,
                    help="lambda con el que se escribe el dataset limpio")
    ap.add_argument("--solo-analisis", action="store_true",
                    help="no reprocesa imágenes; analiza el CSV existente")
    args = ap.parse_args()

    if args.guardar and not args.todo:
        ap.error("--guardar exige --todo: el dataset limpio se escribe completo, no a medias")
    if args.guardar and args.lams and args.lam_guardar not in args.lams:
        ap.error("--lam-guardar debe estar incluido en --lams")
    if args.guardar and not args.lams:
        args.lams = [args.lam_guardar]

    csv_path = Path("rasgos_completo.csv" if args.todo else "rasgos_prueba.csv")
    if args.solo_analisis:
        datos = pd.read_csv(csv_path, dtype={"lam": str})
    else:
        datos = procesar_dataset(csv_path,
                                 max_por_clase=None if args.todo else args.max_por_clase,
                                 lams=args.lams, guardar=args.guardar,
                                 lam_guardar=args.lam_guardar)
    analizar(datos)