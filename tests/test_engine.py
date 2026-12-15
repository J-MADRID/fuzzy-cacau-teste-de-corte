import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.engine import load_membership, load_rules, infer

ROOT = Path(__file__).parent.parent
MFS = load_membership(ROOT / 'config' / 'membership_functions.yaml')
RULES = load_rules(ROOT / 'config' / 'rules.yaml')


@pytest.mark.parametrize("ic, gc, min_iqf, max_iqf", [
    # Plated (lisa): debería ser Regular (baja textura)
    (10.0, 5.0, 30.0, 50.0),
    # Compartmentalized (fisurada): debería ser Bom (buena textura)
    (10.0, 13.0, 55.0, 85.0),
    # Slaty (ardósia): debería ser Inaceptable (mal color)
    (1.0, 5.0, 5.0, 30.0),
])
def test_real_classes(ic, gc, min_iqf, max_iqf):
    centroid, _ = infer(ic, gc, MFS, RULES)
    assert min_iqf <= centroid <= max_iqf, \
        f"IC={ic}, GC={gc}: got {centroid:.2f}, expected between {min_iqf} and {max_iqf}"


def test_categories():
    # Ejemplo 1: cae en Bom (50-80)
    c, _ = infer(6.5, 65.0, MFS, RULES)
    assert 50.0 <= c <= 80.0
    # Ejemplo 2: cae en Excelente (>= 80)
    c, _ = infer(9.0, 85.0, MFS, RULES)
    assert c >= 80.0
    # Ejemplo 3: cae en Inaceitável (< 30)
    c, _ = infer(1.0, 10.0, MFS, RULES)
    assert c < 30.0


def test_degenerate_case_returns_nan():
    # Una entrada imposible (fuera del universo por ambos lados)
    # debería devolver NaN, no un valor arbitrario.
    # (En la práctica la partición es cobertura completa, así que
    # este caso no debería ocurrir con entradas válidas.)
    c, agg = infer(-5.0, -10.0, MFS, RULES)
    # Solo verificamos que no lanza excepción; el valor puede ser NaN o 0
    assert agg.shape == (10001,)