"""Calcula IC, GC, IQF e categoria para as 800 imagens corrigidas.

Uso:  python scripts/processar_dataset.py --limpo data/dataset_limpio
Saída: dados/resultados.csv (classe, arquivo, parte, ic, gc, iqf, categoria)
"""
import sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import argparse
import cv2
import pandas as pd
from src.image_processor import segment_bean
from src.color_extractor import extract_ic
from src.texture_extractor import extract_gc
from src.engine import load_membership, load_rules, infer

CLASSES = ['Compartmentalized_Brown', 'Plated_Brown', 'Compartmentalized_PartiallyPurple',
           'Plated_PartiallyPurple', 'Compartmentalized_Purple', 'Plated_Purple',
           'Compartmentalized_Slaty', 'Plated_Slaty']


def categoria(iqf):
    return 'Inaceitável' if iqf < 30 else 'Regular' if iqf < 50 else 'Bom' if iqf < 80 else 'Excelente'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limpo', default='data/dataset_limpio', type=Path)
    ap.add_argument('--particao', default=RAIZ / 'dados' / 'sessoes_particao.csv', type=Path)
    ap.add_argument('--saida', default=RAIZ / 'dados' / 'resultados.csv', type=Path)
    a = ap.parse_args()
    mfs = load_membership(RAIZ / 'config' / 'membership_functions.yaml')
    regras = load_rules(RAIZ / 'config' / 'rules.yaml')
    parte = pd.read_csv(a.particao).set_index(['classe', 'arquivo']).parte
    linhas = []
    for c in CLASSES:
        imgs = sorted(p for p in (a.limpo / c).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        print(f'{c}: {len(imgs)} imagens')
        for p in imgs:
            img = cv2.imread(str(p))
            m = segment_bean(img)
            ic, gc = extract_ic(img, m), extract_gc(img, m)
            iqf, _ = infer(ic, gc, mfs, regras)
            linhas.append((c, p.name, parte.get((c, p.name), ''), ic, gc, iqf, categoria(iqf)))
    df = pd.DataFrame(linhas, columns=['classe', 'arquivo', 'parte', 'ic', 'gc', 'iqf', 'categoria'])
    a.saida.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(a.saida, index=False)
    print(df[df.parte == 'teste'].groupby('classe').iqf.mean().round(1))
