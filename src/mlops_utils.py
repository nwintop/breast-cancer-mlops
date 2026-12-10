import numpy as np


def quality_gate(accuracy, recall, precision):
    return (
        accuracy >= 0.94
        and recall >= 0.95
        and precision >= 0.90
    )


def calculate_psi(reference, production, bins=10):
    reference = np.asarray(reference)
    production = np.asarray(production)

    edges = np.histogram_bin_edges(reference, bins=bins)

    ref_counts, _ = np.histogram(reference, bins=edges)
    prod_counts, _ = np.histogram(production, bins=edges)

    ref_pct = np.maximum(ref_counts / len(reference), 0.0001)
    prod_pct = np.maximum(prod_counts / len(production), 0.0001)

    return float(np.sum(
        (prod_pct - ref_pct) * np.log(prod_pct / ref_pct)
    ))
