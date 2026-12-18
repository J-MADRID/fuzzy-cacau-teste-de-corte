# Classificador fuzzy Mamdani da qualidade da fermentação de amêndoas de cacau

![Python](https://img.shields.io/badge/Python-3.10-blue) ![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green) ![Testes: pytest](https://img.shields.io/badge/testes-pytest-brightgreen)

> **English summary.** Cocoa quality depends on how well the beans were fermented, and in Brazil this is still judged by eye in the *cut test*. This project turns a photo of each cut bean into two measurements — a **Color Index (IC)** computed in CIELAB and a **Compartmentalization Degree (GC)**, the share of the cotyledon covered by internal cracks — and combines them with a **Mamdani fuzzy inference system** (9 readable rules, implemented from scratch, no fuzzy-logic libraries) into a **Fermentation Quality Index (IQF)**. It also studies the system mathematically (output range, constant-output regions, monotonicity, t-norm sensitivity) and simulates how per-bean results translate into a lot-level grade under the Brazilian standard. Evaluated on 431 held-out images from a public dataset, the mean IQF goes from 12.5 (plated slaty beans) to 69.9 (compartmentalized brown beans). The results are descriptive: there is no independent expert assessment.
>
> **Stack:** Python · NumPy · OpenCV · scikit-image · pandas · SciPy · pytest

Código do artigo *Classificador fuzzy Mamdani da qualidade da fermentação de amêndoas de cacau a partir de imagens do teste de corte: propriedades matemáticas e agregação por lote*, apresentado à disciplina Introdução à Teoria Fuzzy e Aplicações (UESC, 2026).

## Por que este projeto

No teste de corte (IN MAPA n. 38/2008), 300 amêndoas de cada lote são cortadas e classificadas **a olho**, em categorias fechadas, enquanto a fermentação é um processo **gradual**: uma amêndoa em transição entre violeta e marrom precisa cair em uma única classe. A lógica fuzzy trata essa vagueza de forma natural, e um sistema Mamdani permite escrever o conhecimento de classificação como regras que qualquer pessoa pode ler e discutir.

Este projeto:

- extrai de cada imagem duas variáveis objetivas (IC e GC) com visão computacional clássica;
- combina essas variáveis por um sistema de inferência fuzzy próprio, com propriedades matemáticas demonstradas;
- leva o resultado de cada amêndoa até a **decisão sobre o lote**, com a incerteza da amostra de 300 amêndoas.

## Como funciona

```mermaid
flowchart LR
    A[Imagem da amêndoa<br/>no teste de corte] --> B[Correção do<br/>color spill verde]
    B --> C[Segmentação<br/>do cotilédone]
    C --> D[IC — Índice de Cor<br/>CIELAB, 0 a 10]
    C --> E[GC — Grau de<br/>Compartimentação, %]
    D --> F[SIF Mamdani<br/>9 regras]
    E --> F
    F --> G[IQF<br/>11,7 a 92,2]
    G --> H[Agregação<br/>por lote]
```

| Variável | Significado | Faixa |
|---|---|---|
| IC — Índice de Cor | posição da cor média (CIELAB) no eixo ardósia → marrom | 0 a 10 |
| GC — Grau de Compartimentação | % da área do cotilédone ocupada por fissuras | 0 a 100 |
| IQF — Índice de Qualidade de Fermentação | saída do SIF (centroide) | 11,7 a 92,2 |

O SIF usa t-norma do mínimo, truncamento, agregação pelo máximo e defuzzificação pelo centroide. É implementação própria, sem bibliotecas de lógica fuzzy.

**Exemplo de inferência** para a amêndoa CB_001 (IC = 7,59; GC = 10,53 %): duas regras disparam e o centroide da saída agregada dá IQF = 64,0 (categoria Bom).

![Inferência para uma amêndoa](docs/img/fig_inferencia.png)

## Resultados

Resultados nas **431 imagens de teste**, de sessões de captura que não foram usadas para ajustar o sistema.

**IQF por classe.** As médias seguem a ordem esperada pela cor, de 69,9 (compartimentada marrom) a 12,5 (lisa ardósia), com associação forte entre classe e IQF (Kruskal–Wallis H = 260,1; ε² = 0,60). As classes intermediárias se sobrepõem bastante.

![IQF por classe no conjunto de teste](docs/img/fig_boxplot.png)

**Superfície de decisão.** O IQF fica sempre em [11,7; 92,2], e grandes regiões do domínio produzem saída constante: 44 % das amêndoas de teste caem exatamente em um dos quatro valores de platô.

![Superfície IQF(IC, GC)](docs/img/fig_superficie.png)

**Principais achados**

- O IC separa muito bem a ardósia da marrom (AUC = 0,99), mas pouco a violeta da parcialmente violeta (AUC = 0,63).
- Trocar o mínimo pelo produto como t-norma muda a categoria de apenas 0,5 % das amêndoas. A t-norma de Łukasiewicz deixa 11 amêndoas de teste sem nenhuma regra ativa.
- Em lotes simulados de 300 amêndoas, 84 % ficaram perto demais de um limite da norma para que a amostra decida o tipo, e isso também acontece com classificação perfeita (64 %): a incerteza vem do tamanho da amostra, não só do classificador.
- Frente ao limite de 65 % de amêndoas bem fermentadas, a decisão do lote acertou 90,9 % dos lotes simulados.

## Estrutura

```
config/   funções de pertinência e base de regras (YAML)
src/      segmentação, Índice de Cor, Grau de Compartimentação e motor de inferência
scripts/  etapas para reproduzir os resultados, na ordem de execução
dados/    sessões de captura e partição desenvolvimento/teste das 800 imagens
tests/    testes do motor de inferência e das funções de pertinência
docs/img/ figuras do artigo usadas neste README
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

## Autor

**Juan Camilo Madrid Puerta** — estudante de Matemática · [LinkedIn](https://www.linkedin.com/in/juan-camilo-madrid-puerta-805386235)

## Licença

Código sob licença MIT (ver `LICENSE`). As imagens pertencem aos autores do *dataset*.
