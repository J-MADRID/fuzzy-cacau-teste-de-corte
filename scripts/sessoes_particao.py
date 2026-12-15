"""Sessões de captura e partição desenvolvimento/teste (Seção 3.2 do artigo).

1. Lê a data/hora EXIF (DateTimeOriginal) das 1400 imagens originais do dataset.
2. Ordena no tempo e abre nova sessão quando o intervalo entre fotos consecutivas
   passa de 30 min (22 sessões; 18 contêm imagens das oito classes estudadas).
3. Escolhe, por busca exaustiva entre as 2^18 atribuições das sessões, a divisão em
   que cada classe tem ao menos uma sessão em cada parte e a fração de cada classe no
   desenvolvimento fica mais próxima de 50 % (mínimos quadrados; empate: menos imagens
   no desenvolvimento).

Uso:  python scripts/sessoes_particao.py --originais data/original
Saída: dados/sessoes_particao.csv (classe, arquivo, sessao, data_hora, parte)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ['Compartmentalized_Brown', 'Plated_Brown', 'Compartmentalized_PartiallyPurple',
           'Plated_PartiallyPurple', 'Compartmentalized_Purple', 'Plated_Purple',
           'Compartmentalized_Slaty', 'Plated_Slaty']


def ler_exif(raiz: Path) -> pd.DataFrame:
    linhas = []
    for pasta in sorted(p for p in raiz.iterdir() if p.is_dir()):
        for img in sorted(pasta.iterdir()):
            if img.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            ex = Image.open(img).getexif()
            dt = ex.get_ifd(0x8769).get(36867) or ex.get(306)
            linhas.append((pasta.name, img.name, dt))
    df = pd.DataFrame(linhas, columns=['classe', 'arquivo', 'data_hora'])
    df['data_hora'] = pd.to_datetime(df.data_hora, format='%Y:%m:%d %H:%M:%S')
    return df


def sessoes(df: pd.DataFrame, intervalo_min: float = 30) -> pd.DataFrame:
    df = df.sort_values('data_hora').reset_index(drop=True)
    df['sessao'] = (df.data_hora.diff() > pd.Timedelta(minutes=intervalo_min)).cumsum() + 1
    return df


def particao(df: pd.DataFrame):
    ct = pd.crosstab(df.classe, df.sessao)
    ses, X = list(ct.columns), ct.values
    tot, n, melhor = X.sum(1), len(ses), None
    for mask in range(1, 2 ** n - 1):
        sel = np.array([(mask >> i) & 1 for i in range(n)], bool)
        dev = X[:, sel].sum(1)
        if ((dev == 0) | (dev == tot)).any():
            continue
        chave = (round(float(((dev / tot - 0.5) ** 2).sum()), 10), int(dev.sum()))
        if melhor is None or chave < melhor[0]:
            melhor = (chave, sel.copy())
    return [s for s, b in zip(ses, melhor[1]) if b]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--originais', default='data/original', type=Path)
    ap.add_argument('--saida', default='dados/sessoes_particao.csv', type=Path)
    a = ap.parse_args()
    todas = sessoes(ler_exif(a.originais))
    print('sessões (1400 imagens):', todas.sessao.nunique())
    est = todas[todas.classe.isin(CLASSES)].copy()
    print('sessões com imagens das 8 classes:', est.sessao.nunique())
    dev = particao(est)
    est['parte'] = np.where(est.sessao.isin(dev), 'dev', 'teste')
    print('desenvolvimento:', sorted(dev), '| imagens:', est.parte.value_counts().to_dict())
    a.saida.parent.mkdir(parents=True, exist_ok=True)
    est.sort_values(['classe', 'arquivo'])[['classe', 'arquivo', 'sessao', 'data_hora', 'parte']].to_csv(a.saida, index=False)
