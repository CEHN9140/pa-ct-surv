import unittest
from protocol import ROOT
import torch
from relations import pair_targets,relation_loss


class RelationTest(unittest.TestCase):
    def test_pair_orientation_and_censor_ties(self):
        t=torch.tensor([1.,1.,2.,2.]);e=torch.tensor([1,0,1,0]);r=torch.tensor([[1.,2.],[0.,0.],[0.,0.],[-1.,-1.]])
        mask,_=pair_targets(t,e,r,torch.zeros(4,dtype=torch.long),'B')
        self.assertEqual(set(map(tuple,mask.nonzero().tolist())),{(0,1),(0,2),(0,3),(2,3)})

    def test_no_wrong_transfer_cap_and_fold_isolation(self):
        refs=torch.tensor([[0.,2.],[1.,0.],[-2.,3.]],requires_grad=True)
        t=torch.tensor([1.,2.,3.]);e=torch.ones(3);p=torch.tensor([0,0,1])
        c,cm=pair_targets(t,e,refs,p,'C');d,dm=pair_targets(t,e,refs,p,'D')
        self.assertFalse(c.any());self.assertEqual(d.nonzero().tolist(),[[0,1]])
        self.assertEqual(dm[0,1].item(),1.);self.assertFalse(cm.requires_grad)
        risk=torch.tensor([0.,1.,0.],requires_grad=True)
        loss,n=relation_loss(risk,t,e,refs,p,'D');loss.backward()
        self.assertEqual(n,1);self.assertIsNone(refs.grad)
        torch.testing.assert_close(risk.grad,torch.tensor([-1.,1.,0.]))

    def test_missing_outer_validation_reference_cannot_enter_loss(self):
        with self.assertRaises(ValueError):
            relation_loss(torch.zeros(2,requires_grad=True),torch.tensor([1.,2.]),torch.ones(2),
                torch.full((2,2),float('nan')),torch.full((2,),-1),'D')

    def test_satisfied_margin_empty_set_and_pure_cox(self):
        t=torch.tensor([1.,2.]);e=torch.ones(2);refs=torch.tensor([[2.,0.],[0.,1.]])
        r=torch.tensor([2.,0.],requires_grad=True)
        loss,n=relation_loss(r,t,e,refs,torch.zeros(2,dtype=torch.long),'D')
        self.assertEqual(n,1);self.assertEqual(loss.item(),0.)
        empty,n=relation_loss(r,t,e,refs,torch.tensor([0,1]),'D')
        empty.backward();self.assertEqual(n,0);self.assertTrue(torch.isfinite(r.grad).all())


class TeacherTest(unittest.TestCase):
    def test_common_initialization_and_joint_gradient(self):
        from network import build_teacher
        groups={str(i):[2*i,2*i+1] for i in range(7)}
        torch.manual_seed(123);a=build_teacher(14,groups).eval()
        torch.manual_seed(123);b=build_teacher(14,groups).eval()
        for key,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
        ct=torch.randn(3,14,requires_grad=True);pa=torch.randn(3,25,1280,requires_grad=True)
        risk=a(ct,pa)[0]
        loss,_=relation_loss(risk,torch.tensor([1.,2.,3.]),torch.ones(3),
            torch.tensor([[1.,2.],[0.,1.],[-1.,0.]]),torch.zeros(3,dtype=torch.long),'D')
        # Also retain the actual Cox training path if all hinge margins happen to be satisfied.
        from loss import cox_loss
        (loss+cox_loss(risk,torch.tensor([1.,2.,3.]),torch.ones(3))).backward()
        self.assertGreater(ct.grad.norm().item(),0);self.assertGreater(pa.grad.norm().item(),0)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
