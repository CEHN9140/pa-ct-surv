import unittest
from protocol import ROOT
import numpy as np,torch
from readout import Objective,fit,predict
from loss import cox_loss


class ProbeTest(unittest.TestCase):
    def test_breslow_gradient_and_ties(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(9,5));t=np.array([1,2,2,3,3,4,5,6,6.]);e=np.array([1,1,0,1,1,0,1,0,1])
        b=rng.normal(size=5);penalty=np.array([.1,.1,.3,.3,.3])
        value,g=Objective(x,t,e,penalty,'cpu')(b)
        beta=torch.tensor(b,requires_grad=True);loss=cox_loss(torch.tensor(x)@beta,torch.tensor(t),torch.tensor(e))+.5*(torch.tensor(penalty)*beta.square()).sum();loss.backward()
        self.assertAlmostEqual(value,float(loss),places=7);np.testing.assert_allclose(g,beta.grad.numpy(),atol=1e-8,rtol=1e-7)

    def test_audit_entrypoint_imports_from_outside_repo(self):
        import subprocess,sys,tempfile
        from protocol import HERE
        code=f"import sys,runpy; sys.path.insert(0,{str(HERE)!r}); runpy.run_path({str(HERE/'finish.py')!r},run_name='audit_import_test')"
        with tempfile.TemporaryDirectory() as directory:
            result=subprocess.run([sys.executable,'-I','-c',code],cwd=directory,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_float32_features_use_float64_scaler_audit(self):
        rng=np.random.default_rng(9);p=rng.normal(size=(25,6)).astype(np.float32);c=rng.normal(size=(25,4)).astype(np.float32)
        model,_=fit(p,c,np.arange(1,26.),np.ones(25),1.,1.,device='cpu')
        np.testing.assert_allclose(model['mean'],np.concatenate([p,c],1).astype(np.float64).mean(0),atol=1e-12,rtol=1e-12)

    def test_fit_and_reload(self):
        rng=np.random.default_rng(3);p=rng.normal(size=(30,6));c=rng.normal(size=(30,4));t=np.arange(1,31.);e=np.ones(30)
        model,info=fit(p,c,t,e,.1,1.,device='cpu');self.assertTrue(info['converged']);self.assertTrue(np.isfinite(predict(model,p,c)).all())
        mu=model['mean'].copy();predict(model,p+100,c);np.testing.assert_array_equal(mu,model['mean'])


if __name__=='__main__':unittest.main()
