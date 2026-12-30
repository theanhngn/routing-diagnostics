import unittest
import importlib.util
import numpy as np
import pandas as pd
from paired import read, score, sensitivity


class Replay(unittest.TestCase):
    def test_per_position_alignment(self):
        ref = pd.read_csv('native_actions.csv.gz').set_index(['seed','image'])
        tables = []
        for start in [10,20,30]:
            d = read(f'paired_{start}.npz')
            self.assertEqual(set(d.seed),set(range(start,start+10)))
            self.assertEqual(len(d),58000)
            self.assertTrue((d.groupby(['seed','image']).current.nunique()==1).all())
            if start < 30:
                for (block,h,j), rows in d.groupby(['block','head','rank']):
                    left = rows.set_index(['seed','image'])
                    right = ref.loc[left.index]
                    for col in ['current','before','label']:
                        np.testing.assert_array_equal(left[col],right[col])
                    k = 2*block+h
                    np.testing.assert_array_equal(left['drop'],right[f'drop_{5*k+j-1}'])
                    if j==5:
                        np.testing.assert_array_equal(left.replacement,right[f'boundary_{k}'])
            tables.append(score(d))
        s = pd.concat(tables,ignore_index=True)
        pd.testing.assert_frame_equal(s,pd.read_csv('paired.csv'),check_dtype=False)
        loo = sensitivity(s,pd.read_csv('native_summary.csv'))
        pd.testing.assert_frame_equal(loo,pd.read_csv('leave_one_out.csv'),check_dtype=False)

    def test_same_image_different_position(self):
        from paired import counts
        d=pd.DataFrame(dict(image=[1,1],block=[0,0],head=[0,0],label=[1,1],before=[1,1],current=[0,0],
                            zero=[1,0],drop=[1,0],replacement=[0,1]))
        for k in ('zero','drop','replacement','current'):
            d[k+'_margin']=0.
        a=counts(d,'repair')
        self.assertEqual(a['both_zero_images'],1)
        self.assertEqual(a['both_replacement_images'],0)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires torch')
class Attention(unittest.TestCase):
    def test_frozen_weights_and_renormalization(self):
        import torch
        from pilot import Block
        torch.manual_seed(101)
        block = Block().eval()
        x = torch.randn(3,16,32)
        cache = []
        def inspect(w,v):
            cache.append((w.detach().clone(),v.detach().clone()))
        _,(rank,_) = block(x,{},inspect=inspect)
        slot = rank[:,1,2]
        block(x,{},zero=(1,slot),inspect=inspect)
        block(x,{1:rank[:,1,[0,1,3,4,4]]},inspect=inspect)
        (w,v),(wz,vz),(wd,vd) = cache
        torch.testing.assert_close(w,wz,atol=0,rtol=0)
        expected = v.clone()
        expected[torch.arange(3),1,slot]=0
        torch.testing.assert_close(expected,vz)
        torch.testing.assert_close(v,vd)
        alpha = w[:,1].gather(2,slot[:,None,None].expand(-1,16,1))
        torch.testing.assert_close((wd@vd)[:,1], (wz@vz)[:,1]/(1-alpha))
        torch.testing.assert_close(wd[:,0],w[:,0])

    def test_live_pairing(self):
        import torch
        from pilot import TinyViT
        from mechanism import measure
        torch.manual_seed(4)
        net = TinyViT().eval()
        x = torch.randn(30,1,8,8)
        y = torch.arange(30)%2
        original = net.readout(net(x)[0]).detach()
        rows = list(measure(net,x,y,0,y,4,np.arange(30)))
        self.assertEqual(len(rows),20)
        for keys, logits, weights in rows:
            self.assertEqual(logits.shape,(20,4,10))
            np.testing.assert_allclose(logits[:,0],original.numpy()[keys[:,2]])
            self.assertTrue((weights>0).all())
        torch.testing.assert_close(net.readout(net(x)[0]),original)
