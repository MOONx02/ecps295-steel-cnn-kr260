"""Fast numerical/layout smoke tests; no dataset needed."""
import unittest
from pathlib import Path
import torch
from common import qcodes, qformat, class_id, CNN, FixedCNN, calibrate, STAGES, SHAPES

class Tests(unittest.TestCase):
    def test_round_saturate(self):
        fmt={'W':8,'F':0}
        values=torch.tensor([-200,-1.5,-.5,.5,1.5,200],dtype=torch.float64)
        self.assertEqual(qcodes(values,fmt).tolist(),[-128,-1,0,1,2,127])
        self.assertEqual(qformat(1,16)['F'],14)
    def test_aliases(self):
        prefixes=['Cr','In','Pa','PS','RS','Sc']
        classes=['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']
        for i,(short,long) in enumerate(zip(prefixes,classes)):
            self.assertEqual(class_id(Path(short+'_1.bmp')),i)
            self.assertEqual(class_id(Path(long+'_1.bmp')),i)
            self.assertEqual(class_id(Path(long)/'anything.bmp'),i)
    def test_shapes_and_lattice(self):
        torch.manual_seed(1)
        model=CNN().eval(); x=torch.rand(2,1,64,64)
        cfg=calibrate(model,x,[0],16,batch=1)
        with torch.no_grad():
            trace=FixedCNN(model,cfg)(x,trace=True)
        for name,shape in zip(STAGES,SHAPES):
            self.assertEqual(tuple(trace[name].shape),(2,)+shape)
            self.assertTrue(torch.equal(trace[name],trace[name].floor()))
if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
