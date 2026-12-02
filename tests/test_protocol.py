import csv,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmarks'))
from prepare_inputs import hydrostatic
from build_grids import resample_nn
class ProtocolTests(unittest.TestCase):
    def test_hydrostatic(self):
        p=hydrostatic(100,50.)
        self.assertEqual(p.shape,(100,));self.assertTrue(np.all(np.diff(p)>0))
        z=(np.arange(100)+.5)*50
        np.testing.assert_allclose(np.exp(-4.4e-5*(p-100)),1-4.4e-5*1000*9.80665e-5*z,rtol=0,atol=1e-14)
    def test_resample(self):
        a=np.arange(8).reshape(2,2,2)
        np.testing.assert_array_equal(resample_nn(a,(2,2,2)),a)
        np.testing.assert_array_equal(resample_nn(a,(4,4,4)),a.repeat(2,0).repeat(2,1).repeat(2,2))
    def test_config(self):
        with (ROOT/'config/experiments.csv').open() as f:r=list(csv.DictReader(f))
        self.assertEqual(len(r),41);self.assertEqual(len({x['tag'] for x in r}),41)
        self.assertTrue(all(x['backend']=='gpu' and x['storage']=='compact' and x['hydrostatic']=='compressible' for x in r))
        self.assertTrue(all(float(x['tol'])==1e-7 for x in r if x['group']!='tol'))
        self.assertEqual({float(x['dt']) for x in r if x['group']=='dt'},{5,2.5,1,.5,.25})
        self.assertEqual({float(x['tol']) for x in r if x['group']=='tol'},{1e-5,1e-6,1e-7,1e-8,1e-9})
        self.assertTrue(all((x['days'],x['inj'],x['report'])==('1460','730','73') for x in r if x['case']=='spe10'))
if __name__=='__main__':unittest.main()
