"""Âncoras do Índice de Cor (Seção 3.5 do artigo).

As âncoras são as médias de (L*, a*, b*) dentro da máscara, nas imagens CORRIGIDAS do
conjunto de DESENVOLVIMENTO das classes L-Ardósia (Plated_Slaty) e C-Marrom
(Compartmentalized_Brown). Os valores impressos devem ser copiados em
src/color_extractor.py.

Uso:  python scripts/recalcular_ancoras.py --limpo data/dataset_limpio
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import cv2
import numpy as np
import pandas as pd
from src.image_processor import segment_bean


def lab_medio(img_bgr):
    m = segment_bean(img_bgr) == 255
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(float)
    return [lab[..., 0][m].mean() * 100 / 255, lab[..., 1][m].mean() - 128, lab[..., 2][m].mean() - 128]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limpo', default='data/dataset_limpio', type=Path)
    ap.add_argument('--particao', default='dados/sessoes_particao.csv', type=Path)
    a = ap.parse_args()
    p = pd.read_csv(a.particao)
    for classe, nome in [('Plated_Slaty', 'CENTROIDE_SLATY'), ('Compartmentalized_Brown', 'CENTROIDE_BROWN')]:
        arqs = p[(p.classe == classe) & (p.parte == 'dev')].arquivo
        v = np.mean([lab_medio(cv2.imread(str(a.limpo / classe / f))) for f in arqs], axis=0)
        print(f'{nome} = np.array([{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}])  # {len(arqs)} imagens')
