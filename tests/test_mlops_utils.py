import numpy as np

from src.mlops_utils import quality_gate, calculate_psi


def test_quality_gate_passes():
    assert quality_gate(0.96, 0.96, 0.92) is True


def test_quality_gate_rejects_low_recall():
    assert quality_gate(0.96, 0.90, 0.92) is False


def test_psi_is_low_for_similar_data():
    reference = np.arange(1000)
    production = np.arange(1000)

    psi = calculate_psi(reference, production)

    assert psi < 0.10


def test_psi_detects_distribution_shift():
    reference = np.random.default_rng(42).normal(0, 1, 1000)
    production = np.random.default_rng(43).normal(3, 1, 1000)

    psi = calculate_psi(reference, production)

    assert psi > 0.25
