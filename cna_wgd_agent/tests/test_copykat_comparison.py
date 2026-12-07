"""Prevent silently comparing different populations or misordered predictions."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('copykat_score',Path(__file__).resolve().parents[1]/'scripts/score_copykat_p6.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class CopykatComparisonTests(unittest.TestCase):
    def setUp(self):
        self.arr = {'spot_ids':np.array(['reference','a','b','filtered']),
                    'gene_ids':np.array(['g1','g2']),
                    'relative_cna':np.array([[100,100],[1,3],[3,7],[1000,1000]],dtype=float),
                    'callable_mask':np.ones((4,2),dtype=bool)}

    def score(self, retained=('b','a')):
        return module.matched_profile(self.arr,['reference','a','b','filtered'],['g1','g2'],retained)

    def test_matches_population_excludes_reference_and_filtered(self):
        np.testing.assert_array_equal(self.score(),[2,5])

    def test_rejects_swapped_gene_axis(self):
        self.arr['gene_ids']=np.array(['g2','g1'])
        with self.assertRaises(AssertionError): self.score()

    def test_rejects_swapped_spot_axis(self):
        self.arr['spot_ids']=np.array(['a','reference','b','filtered'])
        with self.assertRaises(AssertionError): self.score()

    def test_rejects_missing_or_duplicate_spot(self):
        for retained in [('a','missing'),('a','a'),()]:
            with self.assertRaises(AssertionError): self.score(retained)

    def test_rejects_uncalled_and_nonfinite_values(self):
        self.arr['callable_mask'][1,0]=False
        with self.assertRaises(AssertionError): self.score()
        self.arr['callable_mask'][1,0]=True
        self.arr['relative_cna'][1,0]=np.nan
        with self.assertRaises(AssertionError): self.score()

    def test_ignores_unselected_genes_but_requires_selected_calls(self):
        self.arr['callable_mask'][:,1]=False
        self.arr['relative_cna'][:,1]=np.nan
        value = module.matched_profile(self.arr,['reference','a','b','filtered'],['g1','g2'],['a','b'],{'g1'})
        np.testing.assert_array_equal(value,[2])
        self.arr['callable_mask'][1,0]=False
        with self.assertRaises(AssertionError):
            module.matched_profile(self.arr,['reference','a','b','filtered'],['g1','g2'],['a','b'],{'g1'})

if __name__=='__main__': unittest.main()
