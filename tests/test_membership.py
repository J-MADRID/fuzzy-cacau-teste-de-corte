import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.membership import triangular, shoulder_left, shoulder_right


def test_triangular_vertex():
    assert triangular(5.0, 2.0, 5.0, 8.0) == pytest.approx(1.0)

def test_triangular_outside():
    assert triangular(1.0, 2.0, 5.0, 8.0) == 0.0
    assert triangular(9.0, 2.0, 5.0, 8.0) == 0.0

def test_triangular_ramps():
    assert triangular(3.5, 2.0, 5.0, 8.0) == pytest.approx(0.5)
    assert triangular(6.5, 2.0, 5.0, 8.0) == pytest.approx(0.5)

def test_shoulder_left():
    assert shoulder_left(1.0, 2.0, 4.0) == 1.0
    assert shoulder_left(2.0, 2.0, 4.0) == 1.0
    assert shoulder_left(3.0, 2.0, 4.0) == pytest.approx(0.5)
    assert shoulder_left(5.0, 2.0, 4.0) == 0.0

def test_shoulder_right():
    assert shoulder_right(5.0, 6.0, 8.0) == 0.0
    assert shoulder_right(6.0, 6.0, 8.0) == 0.0
    assert shoulder_right(7.0, 6.0, 8.0) == pytest.approx(0.5)
    assert shoulder_right(9.0, 6.0, 8.0) == 1.0