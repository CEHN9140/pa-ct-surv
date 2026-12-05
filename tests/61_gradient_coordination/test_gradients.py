import unittest
from protocol import ROOT
import torch
from gradients import combine,dot,step
from network import Teacher


class ProjectionTest(unittest.TestCase):
    def test_conflict_and_nonconflict(self):
        p=[torch.tensor([1.,0.],dtype=torch.float64)]
        for f in [torch.tensor([-2.,3.],dtype=torch.float64),torch.tensor([2.,3.],dtype=torch.float64)]:
            u,s=combine(p,[f],'D');effective=[u[0]-p[0]]
            self.assertGreaterEqual(dot(p,effective).item(),-1e-10)
            if f[0]>0:torch.testing.assert_close(u[0],p[0]+f)
        u,_=combine(p,[torch.tensor([-2.,3.],dtype=torch.float64)],'C')
        torch.testing.assert_close(u[0],p[0])

    def test_zero_primary_and_normal_sum(self):
        p=[torch.zeros(2)];f=[torch.tensor([2.,3.])]
        u,s=combine(p,f,'D');torch.testing.assert_close(u[0],f[0]);self.assertTrue(torch.isfinite(u[0]).all())
        p=[torch.tensor([1.,2.])];u,_=combine(p,f,'B');torch.testing.assert_close(u[0],p[0]+f[0])

    def test_exact_fused_function_and_ct_readout(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('teacher58test',ROOT/'tests/58_teacher_information_path/models.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        groups={str(i):[2*i,2*i+1] for i in range(7)}
        torch.manual_seed(123);a=Teacher(14,groups).eval()
        torch.manual_seed(123);b=old.MatchedTeacher(14,variant='B',feature_groups=groups,dropout=.25).eval()
        for key,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[key],rtol=0,atol=0)
        ct=torch.randn(2,14);pa=torch.randn(2,25,1280);captured={}
        def hook(m,args):captured['ct']=args[0]
        h=a.ct_risk.register_forward_pre_hook(hook)
        out=a(ct,pa);h.remove();torch.testing.assert_close(out[0],b(ct,pa)[0],rtol=0,atol=0)
        tokens=torch.stack([enc(ct[:,ids]) for enc,ids in zip(a.ct_encoders,groups.values())],1)
        torch.testing.assert_close(captured['ct'],old.value_readout(a.coattn,tokens).mean(1),rtol=0,atol=0)
        sets=[set(map(id,v)) for v in a.groups().values()]
        for i,x in enumerate(sets):
            for y in sets[i+1:]:self.assertFalse(x&y)


class RoutingTest(unittest.TestCase):
    def make(self):
        torch.manual_seed(123)
        return Teacher(14,{str(i):[2*i,2*i+1] for i in range(7)}).eval()

    def test_B_matches_sum_backprop_and_C_matches_primary(self):
        from loss import cox_loss
        ct=torch.randn(3,14);pa=torch.randn(3,25,1280);t=torch.tensor([1.,2.,3.]);e=torch.ones(3)
        for arm in ['B','C']:
            a,b=self.make(),self.make()
            oa=torch.optim.Adam(a.parameters(),lr=1e-4,weight_decay=5e-4)
            ob=torch.optim.Adam(b.parameters(),lr=1e-4,weight_decay=5e-4)
            out=a(ct,pa);lf,lc,lp=[cox_loss(r,t,e) for r in out]
            step(a,oa,(lf,lp,lc),arm)
            out=b(ct,pa);lf,lc,lp=[cox_loss(r,t,e) for r in out]
            (lf+lp+lc if arm=='B' else lp+lc).backward();ob.step()
            groups=['pa','ct','pa_head','ct_head']+(['fusion'] if arm=='B' else [])
            for name in groups:
                for x,y in zip(a.groups()[name],b.groups()[name]):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
