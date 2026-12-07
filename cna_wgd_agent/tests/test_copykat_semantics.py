import numpy as np
import pytest
from test_simulation_human import profile
from bioalgo.simulation_human import generate_human_world
from bioalgo.copykat_semantics import prepare_semantic_view
from bioalgo.autonomous_semantics import _load_simulation,MAX_ENTRIES
from bioalgo.observations import ObservationReader


def test_semantic_view_retains_all_genes_and_exact_selected_public_rows(profile,tmp_path):
    world=generate_human_world(tmp_path/'world',profile,n_spots=96)
    view=prepare_semantic_view(world['observation_manifest'],tmp_path/'view')
    _,actual,_=_load_simulation(__import__('pathlib').Path(view))
    rows=np.load(tmp_path/'view/source_rows.npy')
    with ObservationReader(world['observation_manifest']) as original:
        assert np.array_equal(actual['counts'],original.axes['counts'][rows])
        assert np.array_equal(actual['gene_ids'],original.axes['gene_ids'])
        assert np.array_equal(actual['reference_mask'],original.axes['reference_mask'][rows])
    assert len(rows)==48
    assert actual['counts'].size<=MAX_ENTRIES
    assert actual['reference_mask'].any() and (~actual['reference_mask']).any()
