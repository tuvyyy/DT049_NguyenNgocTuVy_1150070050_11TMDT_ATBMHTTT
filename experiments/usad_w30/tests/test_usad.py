import sys
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from usad import USAD, windows


class USADTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model=USAD(9,[7,5],3)
        self.x=torch.randn(4,9)

    def test_forward_graph_and_score(self):
        w1,w2,w3=self.model(self.x)
        encoded=self.model.encoder(self.x)
        torch.testing.assert_close(w1,self.model.decoder_one(encoded))
        torch.testing.assert_close(w2,self.model.decoder_two(encoded))
        torch.testing.assert_close(w3,self.model.decoder_two(self.model.encoder(w1)))
        expected=.5*(self.x-w1).square().mean(dim=-1)+.5*(self.x-w3).square().mean(dim=-1)
        torch.testing.assert_close(self.model.score(self.x,.5,.5),expected)

    def test_decoder_groups_use_shared_encoder(self):
        a,b=self.model.optimizers(.001)
        a={id(p) for p in a.param_groups[0]["params"]}
        b={id(p) for p in b.param_groups[0]["params"]}
        self.assertEqual(a&b,{id(p) for p in self.model.encoder.parameters()})
        self.assertEqual(a-b,{id(p) for p in self.model.decoder_one.parameters()})
        self.assertEqual(b-a,{id(p) for p in self.model.decoder_two.parameters()})

    def test_epoch_one_reconstruction_and_parameter_update(self):
        a,b=self.model.optimizers(.001)
        w1,_,_=self.model(self.x)
        expected=F.mse_loss(self.x,w1).item()
        before=[p.detach().clone() for p in self.model.parameters()]
        l1,l2=self.model.train_batch(self.x,1,a,b)
        self.assertAlmostEqual(l1,expected)
        self.assertGreaterEqual(l2,0)
        self.assertTrue(any(not torch.equal(old,new) for old,new in zip(before,self.model.parameters())))

    def test_epoch_two_adversarial_sign(self):
        opt1,opt2=self.model.optimizers(.0)
        w1,w2,w3=self.model(self.x)
        mse3=F.mse_loss(self.x,w3).item()
        l1,l2=self.model.train_batch(self.x,2,opt1,opt2)
        self.assertAlmostEqual(l1,.5*(F.mse_loss(self.x,w1).item()+mse3),places=6)
        self.assertAlmostEqual(l2,.5*(F.mse_loss(self.x,w2).item()-mse3),places=6)

    def test_causal_alignment_and_stride(self):
        f=np.arange(20,dtype=np.float32).reshape(10,2)
        first=windows(f,3,2)
        torch.testing.assert_close(first[0],torch.from_numpy(f[1:4]))
        torch.testing.assert_close(first[1],torch.from_numpy(f[3:6]))
        altered=f.copy()
        altered[4:]=-99
        torch.testing.assert_close(windows(altered,3,1)[0],first[0])
