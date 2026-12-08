import argparse,unittest
import torch
from models import DetachedAttention,DetachedTeacher,TokenConcatMaxPAMT


def compare_reader(device):
    torch.manual_seed(123)
    original=torch.nn.MultiheadAttention(256,1,dropout=.25,batch_first=True).to(device)
    replacement=DetachedAttention(256,1,dropout=.25,batch_first=True).to(device)
    replacement.load_state_dict(original.state_dict());replacement.detach_attention=True
    q=torch.randn(3,25,256,device=device,requires_grad=True)
    c=torch.randn(3,7,256,device=device,requires_grad=True)
    errors=[]
    for train in (False,True):
        original.train(train);replacement.train(train)
        torch.manual_seed(9);a=original(q,c,c,need_weights=False)[0]
        cpu_state=torch.random.get_rng_state()
        gpu_state=torch.cuda.get_rng_state() if device=='cuda' else None
        torch.manual_seed(9);b=replacement(q,c,c,need_weights=False)[0]
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        assert torch.equal(cpu_state,torch.random.get_rng_state())
        if gpu_state is not None:assert torch.equal(gpu_state,torch.cuda.get_rng_state())
        errors.append(float((a-b).detach().abs().max()))
    replacement.eval();replacement.zero_grad();q.grad=None;c.grad=None
    replacement(q,c,c,need_weights=False)[0].square().sum().backward()
    assert q.grad is None or float(q.grad.abs().sum())==0
    assert torch.isfinite(c.grad).all() and float(c.grad.norm())>0
    assert float(replacement.in_proj_weight.grad[:512].abs().sum())==0
    assert float(replacement.in_proj_weight.grad[512:].norm())>0
    return errors


class DetachTests(unittest.TestCase):
    def test_reader_forward_and_gradient_cut(self):compare_reader('cpu')

    def test_teacher_direct_and_alignment_gradients(self):
        groups={str(i):[2*i,2*i+1] for i in range(7)}
        torch.manual_seed(123);base=TokenConcatMaxPAMT(14,groups,4,.25).eval()
        rng=torch.random.get_rng_state()
        torch.manual_seed(123);m=DetachedTeacher(14,groups,4,True,.25).eval()
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        for k,v in base.state_dict().items():torch.testing.assert_close(v,m.state_dict()[k],atol=0,rtol=0)
        ct=torch.randn(3,14,requires_grad=True);pa=torch.randn(3,25,1280,requires_grad=True)
        out=m(ct,pa);ref=base(ct,pa)
        torch.testing.assert_close(out[0],ref[0],atol=0,rtol=0)
        torch.testing.assert_close(out[3],ref[3],atol=0,rtol=0)
        out[0].square().sum().backward(retain_graph=True)
        self.assertGreater(float(pa.grad.norm()),0);self.assertGreater(float(ct.grad.norm()),0)
        self.assertEqual(float(m.coattn.in_proj_weight.grad[:512].abs().sum()),0)
        m.zero_grad();out[3].backward()
        for grad in (m.pa_projection[0].weight.grad,m.ct_encoders[0][0].weight.grad):
            self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.norm()),0)


if __name__=='__main__':
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',action='store_true');args,rest=parser.parse_known_args()
    if args.gpu:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        from protocol import dump,HERE
        errors=compare_reader('cuda')
        dump(HERE/'gpu_preflight.json',dict(passed=True,eval_and_train_forward_max_errors=errors,
             same_cpu_cuda_rng=True,qk_gradient_cut=True,value_gradient_preserved=True,
             torch_version=torch.__version__,gpu=torch.cuda.get_device_name()))
        print('PASS GPU forward equality, dropout RNG equality and gradient isolation')
    else:unittest.main(argv=[__file__,*rest])
