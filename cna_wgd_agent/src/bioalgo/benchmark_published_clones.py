"""Verify the paper's CRC clone DNA bins against independently tabulated segments."""
import importlib

import numpy as np
import pandas as pd

from .benchmark_published_dna import published_table

BIN_TABLE = 'Figure_4a_unified_clustered_karyogram.tsv'
SEGMENT_TABLE = 'Figure_4b_clonal_cna_profile.tsv'
HASHES = {BIN_TABLE: 'aa4a99dfa047288f5099fe6079e0fa2ce988f5e5d84a51ac35e3396b6b390d6e',
          SEGMENT_TABLE: 'ef8b5431c63015f37ce7333313068ccc9bf42380b5168fb05d29000d49e11ffd'}
DATASET = 'SlideRNAseq_human_colon'
PATIENT = 'published_human_colon_case'


def published_clone_profiles(root, bins):
    tables = {}
    for name, digest in HASHES.items():
        frame, record = published_table(root, name)
        if record['sha256'] != digest:
            raise ValueError('Published CRC clone source hash changed')
        tables[name] = frame
    raw = tables[BIN_TABLE]
    frames = {}
    for method, rows in raw.loc[raw.component == 'CNA_score'].groupby('method', sort=False):
        frame = rows.rename(columns={'clone_id': 'Clone_ID', 'chromosome': 'Chromosome',
            'start': 'Start', 'end': 'End', 'value': 'CN_Score'})
        # Source Figure 4a IDs use a different convention. Coordinates are the key.
        frame = frame[['Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score']].merge(
            bins, on=['Chromosome', 'Start', 'End'], how='left', validate='many_to_one')
        if frame.isna().any().any() or frame.duplicated(['BinID', 'Clone_ID']).any():
            raise ValueError('Figure 4a bins fail exact pinned hg38 coordinate match')
        frames[method] = frame[['BinID', 'Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score']]
    segments = tables[SEGMENT_TABLE]
    mapper = importlib.import_module('st_cnabench.evaluate.utils.binning').map_to_bin
    checks = []
    for clone, label in [('GT_2', 'Clone A'), ('GT_3', 'Clone B')]:
        groups = list(segments.loc[(segments.profile_type == 'GT') & (segments.panel_clone == label)].groupby('panel_method'))
        cols = ['chromosome', 'start', 'end', 'cna_score']
        base = groups[0][1][cols].sort_values(cols[:3]).reset_index(drop=True)
        for _, rows in groups[1:]:
            pd.testing.assert_frame_equal(base, rows[cols].sort_values(cols[:3]).reset_index(drop=True))
        values = mapper(base.rename(columns={'chromosome': 'Chromosome', 'start': 'Start',
                                            'end': 'End', 'cna_score': 'Value'}), bins)
        subset = frames['GT'].loc[frames['GT'].Clone_ID == clone]
        mapped = values.reindex(subset.BinID)
        if mapped.isna().any() or not np.allclose(mapped, subset.CN_Score, atol=1e-12, rtol=1e-12):
            raise ValueError('CRC published DNA bins disagree with independent figure segment table')
        checks.append({'clone_id': clone, 'figure_4b_label': label, 'bins': len(subset),
            'segments': len(base), 'identical_repeated_panels': len(groups),
            'max_absolute_difference': float(np.max(np.abs(mapped.to_numpy() - subset.CN_Score.to_numpy())))})
    return frames, checks
