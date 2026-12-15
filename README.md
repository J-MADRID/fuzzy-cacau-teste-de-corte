# Classificador fuzzy Mamdani da qualidade da fermentação de amêndoas de cacau

Código do artigo *Classificador fuzzy Mamdani da qualidade da fermentação de amêndoas de cacau a partir de imagens do teste de corte: propriedades matemáticas e agregação por lote*, apresentado à disciplina Introdução à Teoria Fuzzy e Aplicações (UESC, 2026).

O sistema extrai de cada imagem do teste de corte duas variáveis e as combina por um sistema de inferência fuzzy (SIF) do tipo Mamdani com nove regras:

| Variável | Significado | Faixa |
|---|---|---|
| IC — Índice de Cor | posição da cor média (CIELAB) no eixo ardósia → marrom | 0 a 10 |
| GC — Grau de Compartimentação | % da área do cotilédone ocupada por fissuras | 0 a 100 |
| IQF — Índice de Qualidade de Fermentação | saída do SIF (centroide) | 11,7 a 92,2 |

O SIF usa t-norma do mínimo, truncamento, agregação pelo máximo e defuzzificação pelo centroide. É implementação própria, sem bibliotecas de lógica fuzzy.

## Estrutura

```
config/   funções de pertinência e base de regras (YAML)
src/      segmentação, Índice de Cor, Grau de Compartimentação e motor de inferência
scripts/  etapas para reproduzir os resultados, na ordem de execução
dados/    sessões de captura e partição desenvolvimento/teste das 800 imagens
tests/    testes do motor de inferência e das funções de pertinência
```

## Dados

As imagens **não** estão neste repositório. Elas são do *dataset* público de Santos, Palmeira e Jesus (2019):

> SANTOS, F. A.; PALMEIRA, E. S.; JESUS, G. Q. An image dataset of cut-test-classified cocoa beans. **Data in Brief**, v. 24, 103916, 2019. DOI: [10.1016/j.dib.2019.103916](https://doi.org/10.1016/j.dib.2019.103916). Disponível em: http://nbcgib.uesc.br/tedais/

Baixe o *dataset* e coloque as pastas das classes em `data/original/` (por exemplo, `data/original/Compartmentalized_Brown/CB_001.JPG`). São usadas oito classes: `{Compartmentalized,Plated}_{Brown,PartiallyPurple,Purple,Slaty}`.

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pytest                          # testes do SIF
```

## Reprodução

Execute a partir da pasta raiz do repositório:

```bash
# 1. (opcional) escolha da constante da correção cromática por razão de Fisher
python scripts/escolher_omega.py

# 2. correção do "color spill" verde (omega = 0,5; gamma = 0,7) -> data/dataset_limpio/
python scripts/limpar_dataset.py

# 3. sessões de captura (EXIF) e partição desenvolvimento/teste -> dados/sessoes_particao.csv
python scripts/sessoes_particao.py --originais data/original

# 4. âncoras do IC no conjunto de desenvolvimento (já gravadas em src/color_extractor.py)
python scripts/recalcular_ancoras.py

# 5. IC, GC, IQF e categoria de cada amêndoa -> dados/resultados.csv
python scripts/processar_dataset.py
```

O arquivo `dados/sessoes_particao.csv` já está incluído: lista, para cada uma das 800 imagens, a sessão de captura e se ela pertence ao conjunto de desenvolvimento (369 imagens, usadas para estimar as âncoras) ou de teste (431 imagens, usadas para relatar os resultados).

## Uso em uma imagem

```python
import cv2
from pathlib import Path
from src.image_processor import segment_bean
from src.color_extractor import extract_ic
from src.texture_extractor import extract_gc
from src.engine import load_membership, load_rules, infer

mfs = load_membership(Path('config/membership_functions.yaml'))
regras = load_rules(Path('config/rules.yaml'))
img = cv2.imread('data/dataset_limpio/Compartmentalized_Brown/CB_001.JPG')
mask = segment_bean(img)
ic, gc = extract_ic(img, mask), extract_gc(img, mask)
iqf, _ = infer(ic, gc, mfs, regras)
print(f'IC = {ic:.2f}  GC = {gc:.2f} %  IQF = {iqf:.1f}')
```

Nos nomes do código, o termo `VIO` corresponde ao termo **Intermediária** do artigo.

## Limitações

Os resultados são descritivos: não houve avaliação independente por especialistas, as classes do *dataset* estão associadas às sessões de captura e os lotes do artigo são simulados. O sistema não deve ser usado para aprovar ou reprovar lotes reais. Detalhes na Seção 5.2 do artigo.

## Licença

Código sob licença MIT (ver `LICENSE`). As imagens pertencem aos autores do *dataset*.
