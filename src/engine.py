"""
Motor de inferencia fuzzy Mamdani.

Implementamos fuzzificación, activación por mínimo, truncamiento,
agregación por máximo y defuzzificación por centroide.
Sin dependencias de scikit-fuzzy.
"""

from pathlib import Path
import numpy as np
import yaml

from src.membership import triangular, shoulder_left, shoulder_right


_MF_DISPATCH = {
    'triangular': triangular,
    'shoulder_left': shoulder_left,
    'shoulder_right': shoulder_right,
}


def load_membership(path: Path) -> dict:
    """Carga funciones de pertenencia desde YAML."""
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    mfs = {}
    for var, terms in cfg.items():
        mfs[var] = {}
        for name, spec in terms.items():
            mfs[var][name] = (_MF_DISPATCH[spec['type']], spec['params'])
    return mfs


def load_rules(path: Path) -> list:
    """Carga base de reglas desde YAML."""
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def _fuzzify(x: float, terms: dict) -> dict:
    """Devuelve {nombre_termino: grado_pertenencia} para un valor crisp."""
    return {name: fn(x, *params) for name, (fn, params) in terms.items()}


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Regla del trapecio para integral de y sobre x."""
    return float(np.sum((y[1:] + y[:-1]) / 2.0 * np.diff(x)))


def _centroid(z: np.ndarray, mu: np.ndarray) -> float:
    """Centroide del conjunto agregado. Devuelve NaN si el área es nula."""
    den = _trapezoid(mu, z)
    if den == 0.0:
        return float('nan')
    num = _trapezoid(z * mu, z)
    return num / den


def infer(ic: float, gc: float, mfs: dict, rules: list,
          n_points: int = 10001):
    """
    Ejecuta inferencia Mamdani para una amêndoa.

    Parámetros
    ----------
    ic, gc : float
        Valores crisp de entrada.
    mfs : dict
        Salida de load_membership.
    rules : list
        Salida de load_rules.
    n_points : int
        Puntos de discretización del universo de salida.

    Devuelve
    --------
    (centroid, aggregated) : (float, np.ndarray)
        Centroide del IQF y función agregada sobre z in [0, 100].
    """
    z = np.linspace(0.0, 100.0, n_points)
    mu_ic = _fuzzify(ic, mfs['IC'])
    mu_gc = _fuzzify(gc, mfs['GC'])

    aggregated = np.zeros_like(z)
    for rule in rules:
        alpha = min(mu_ic[rule['antecedents']['IC']],
                    mu_gc[rule['antecedents']['GC']])
        if alpha == 0.0:
            continue
        fn_out, params = mfs['IQF'][rule['consequent']]
        mu_out = np.array([min(alpha, fn_out(zi, *params)) for zi in z])
        aggregated = np.maximum(aggregated, mu_out)

    return _centroid(z, aggregated), aggregated