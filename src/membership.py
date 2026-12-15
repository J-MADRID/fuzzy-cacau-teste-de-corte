"""
Funciones de pertenencia para el clasificador fuzzy.

Todas las funciones reciben un valor crisp x y devuelven un grado
de pertenencia en [0, 1].
"""


def triangular(x: float, a: float, b: float, c: float) -> float:
    """Triangular con vértice en b y soporte [a, c]."""
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def shoulder_left(x: float, b: float, c: float) -> float:
    """Hombro izquierdo: 1 para x <= b, desciende a 0 en c."""
    if x <= b:
        return 1.0
    if x <= c:
        return (c - x) / (c - b)
    return 0.0


def shoulder_right(x: float, b: float, c: float) -> float:
    """Hombro derecho: 0 para x <= b, asciende a 1 en c, 1 para x > c."""
    if x <= b:
        return 0.0
    if x <= c:
        return (x - b) / (c - b)
    return 1.0