"""Valid abstention must not silently qualify a developer candidate for promotion."""
from bioalgo.live import development_viability_failure


def test_all_abstaining_output_requires_development_revision():
    assert development_viability_failure({'E1': {'n_callable': 0, 'coverage': 0, 'rmse': None}})


def test_partial_callability_remains_supported_without_claiming_quality():
    assert development_viability_failure({'E1': {'n_callable': 500, 'coverage': .5, 'rmse': 2.0}}) is None


def test_undefined_pearson_for_constant_truth_does_not_block_development():
    assert development_viability_failure({'E1': {'n_callable': 1000, 'rmse': 0.0, 'pearson': None}}) is None
