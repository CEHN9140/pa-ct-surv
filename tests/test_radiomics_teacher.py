import joblib
import numpy as np
import pandas as pd
import pytest
import torch


@pytest.mark.parametrize('grouping,expected',[('class',7),('source',13)])
@pytest.mark.parametrize('l2',[False,True])
@pytest.mark.parametrize('pa_model',['abmil','gabmil'])
def test_crossattention_grouping_direction_gradients_reload(grouping,expected,l2,pa_model):
    from dataset import radiomics_feature_groups
    from model.radiomics import RadiomicsTeacher
    from loss import cox_loss
    names=['original_shape_Sphericity']
    sources=['original']+[f'log-sigma-{i}-0-mm-3D' for i in (1,2,3)]+[
        'wavelet-'+s for s in ('LLL','LLH','LHL','LHH','HLL','HLH','HHL','HHH')]
    names += [f'{s}_{c}_Example' for s in sources
              for c in ('firstorder','glcm','glrlm','glszm','gldm','ngtdm')]
    groups=radiomics_feature_groups(names,grouping)
    assert len(groups)==expected
    assert sorted(i for indices in groups.values() for i in indices)==list(range(len(names)))
    if grouping=='source':
        assert groups['shape']==[0] and 0 not in groups['original']
    torch.manual_seed(123)
    config=dict(input_dim=len(names),fusion_type='crossattention',dropout=.25,
                pa_l2_normalize=l2,feature_groups=groups,pa_model=pa_model)
    model=RadiomicsTeacher(**config).eval()
    ct=torch.randn(6,len(names));pa=torch.randn(6,25,1280)
    captured=[]
    h=model.coattn.register_forward_pre_hook(lambda m,args:captured.append(args))
    risk,ct_risk,pa_risk,weights=model(ct,pa,return_attention=True)
    h.remove()
    q,k,v=captured[0]
    assert q.shape==(6,25,256) and k.shape==v.shape==(6,expected,256)
    torch.testing.assert_close(k,v)
    torch.testing.assert_close(weights.sum(-1),torch.ones(6,25))
    normalized=torch.nn.functional.normalize(pa,dim=-1) if l2 else pa
    torch.testing.assert_close(q,model.pa_projection(model.pa_branch.compression(normalized)))
    for idx,indices in enumerate(groups.values()):
        torch.testing.assert_close(k[:,idx],model.ct_encoders[idx](ct[:,indices]))
    cox_loss(risk,torch.arange(1,7,dtype=torch.float),torch.tensor([1,0,1,1,0,1])).backward()
    for module in [model.pa_branch.compression[0],model.pa_projection[0],model.coattn,
                   *[encoder[0] for encoder in model.ct_encoders]]:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
    if pa_model == 'gabmil':
        for module in (model.pa_branch.attention_U[0], model.pa_branch.attention_V[0]):
            assert module.weight.grad is not None and module.weight.grad.abs().sum()>0
    restored=RadiomicsTeacher(**config).eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(ct,pa)[0],risk)
    assert all(x.shape==(6,) for x in (risk,ct_risk,pa_risk))


def test_radiomics_groups_reject_unknown_features():
    from dataset import radiomics_feature_groups
    with pytest.raises(ValueError):
        radiomics_feature_groups(['not_a_radiomics_feature'],'class')


@pytest.mark.parametrize('fusion',['concat','bilinear','gated','weighted'])
@pytest.mark.parametrize('l2',[False,True])
def test_teacher_shapes_gradients_l2_and_reload(fusion,l2,tmp_path):
    from model.radiomics import RadiomicsTeacher
    from loss import cox_loss
    torch.manual_seed(123)
    model=RadiomicsTeacher(13,fusion,.25,l2)
    ct=torch.randn(6,13);pa=torch.randn(6,25,1280)
    seen=[]
    hook=model.pa_branch.compression.register_forward_pre_hook(lambda m,x:seen.append(x[0].detach()))
    risk=model(ct,pa)
    assert len(risk)==3 and all(x.shape==(6,) for x in risk)
    assert model.ct_encoder[0].in_features==13 and model.ct_encoder[0].out_features==256
    torch.testing.assert_close(seen[0],torch.nn.functional.normalize(pa,dim=-1) if l2 else pa)
    hook.remove()
    loss=cox_loss(risk[0],torch.arange(1,7,dtype=torch.float),torch.tensor([1,0,1,1,0,1]))
    loss.backward()
    assert model.ct_encoder[0].weight.grad.abs().sum()>0
    assert model.pa_branch.compression[0].weight.grad.abs().sum()>0
    if fusion=='weighted':
        expected=model.risk_weight.sigmoid()*risk[1]+(1-model.risk_weight.sigmoid())*risk[2]
        torch.testing.assert_close(risk[0],expected)
        assert model.risk_weight.grad is not None
    model.eval()
    with torch.no_grad():expected=model(ct,pa)[0]
    torch.save(model.state_dict(),tmp_path/'model.pth')
    restored=RadiomicsTeacher(13,fusion,.25,l2).eval()
    restored.load_state_dict(torch.load(tmp_path/'model.pth',weights_only=True))
    with torch.no_grad():torch.testing.assert_close(restored(ct,pa)[0],expected)


def test_paired_dataset_keeps_same_csv_row_and_train_scaler(tmp_path):
    from dataset import RadiomicsPaDataset
    paths=[]
    for i in range(6):
        p=tmp_path/f'{i}.pt';torch.save(torch.full((25,1280),float(i)),p);paths.append(str(p))
    cohort=pd.DataFrame(dict(case_id=[str(i) for i in range(6)],pa_path=paths,
                              time=np.arange(1,7),event=[1,0,1,0,1,0]))
    features=pd.DataFrame({'a':[0.,1.,2.,3.,4.,1000.],'b':[2.,3.,4.,5.,6.,2000.]})
    data=RadiomicsPaDataset(cohort,features,np.arange(4))
    np.testing.assert_allclose(data.preprocessor.named_steps['scale'].mean_,[1.5,3.5])
    ct,pa,event,time,case=data[5]
    assert case=='5' and pa.shape==(25,1280) and (pa==5).all() and time==6
    joblib.dump(data.preprocessor,tmp_path/'prep.joblib')
    np.testing.assert_allclose(ct.numpy(),joblib.load(tmp_path/'prep.joblib').transform(features.iloc[[5]])[0],rtol=1e-6)
