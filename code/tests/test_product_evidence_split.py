import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from products.plot_product_evidence_split import smooth_md_per_seed, SPECIES, MATERIALS

class SeedSmoothingTest(unittest.TestCase):
    def make_data(self):
        frames=[]
        for material in MATERIALS:
            n=61
            data={'material':[material]*n,'time_ps':np.arange(n)*.01}
            for species in SPECIES:
                for seed in (26083101,26083102,26083103):
                    data[f'{species}_seed_{seed}']=np.zeros(n,dtype=int)
            frames.append(pd.DataFrame(data))
        return pd.concat(frames,ignore_index=True)

    def test_centered_window_and_edges_do_not_mutate_input(self):
        source=self.make_data()
        first=source.material==MATERIALS[0]
        for seed,val in zip((26083101,26083102,26083103),(2,1,0)):
            source.loc[first,f'H2O_seed_{seed}']=val
        idx=source.index[first][0]
        source.loc[idx,'HCl_seed_26083101']=3
        before=source.copy(deep=True)
        result=smooth_md_per_seed(source)
        pd.testing.assert_frame_equal(source,before)
        d=result[first].reset_index(drop=True)
        self.assertAlmostEqual(d.loc[0,'HCl_mean'],1/26)
        self.assertAlmostEqual(d.loc[25,'HCl_mean'],1/51)
        self.assertEqual(d.loc[26,'HCl_mean'],0)
        self.assertAlmostEqual(d.loc[30,'H2O_mean'],1)
        self.assertAlmostEqual(d.loc[30,'H2O_sd'],1)
        self.assertTrue(np.isnan(d.loc[30,'H2O_lower_positive']))

    def test_small_positive_lower_bounds_are_not_discarded(self):
        source=self.make_data()
        for seed,val in zip((26083101,26083102,26083103),(2,2,0)):
            source[f'H2O_seed_{seed}']=val
        result=smooth_md_per_seed(source)
        self.assertAlmostEqual(result.iloc[30]['H2O_lower_positive'], 4/3 - np.std([2,2,0],ddof=1))
        self.assertGreater(result.iloc[30]['H2O_lower_positive'],0)

if __name__=='__main__':
    unittest.main()
