"""Reload a variable-bag joint teacher and reproduce real validation risks."""
import torch
from common import *
from worker import load_variable_module
from dataset import load_radiomics_cohort,load_radiomics_features


def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.set_num_threads(1)
    job=json.loads((HERE/'smoke/job.json').read_text())
    base=HERE/'smoke'/job['name'];ckpt=base/'checkpoints/fold_0'
    assert json.loads((base/'results/completed.json').read_text())['smoke']
    mod=load_variable_module()
    model=mod.VariableTeacher(**yaml.safe_load((ckpt/'model_config.yaml').read_text())).cuda().eval()
    model.load_state_dict(torch.load(ckpt/'best_model.pth',map_location='cuda',weights_only=True))
    c=load_radiomics_cohort(COHORT);x=load_radiomics_features(FEATURES,c)
    source=Path('/home/gly001/cqj/data/lung_cancer/pathology/virchow/virchow2')
    selections=Path('/home/gly001/cqj/EAGLE/output/pa_ct_surv/eagle_stamp_top25_virchow2/selections')
    c['pa_path']=[str(source/f'{p}.h5') for p in c.pa_id]
    c['selection_path']=[str(selections/p/'selection.h5') for p in c.pa_id]
    d=mod.VariableDataset(c,x,np.flatnonzero(c.split.ne(0)),job['patches'])
    saved=pd.read_csv(base/'results/fold_0/val_predictions.csv',dtype={'case_id':str}).set_index('case_id')
    count=0
    with torch.no_grad():
        for i in np.flatnonzero(c.split.eq(0)):
            ct,pa,event,time,case_id=d[i]
            risk=float(model(ct.unsqueeze(0).cuda(),pa.unsqueeze(0).cuda())[0].item())
            np.testing.assert_allclose(risk,saved.loc[case_id,'risk_score'],atol=1e-6,rtol=1e-6)
            count+=1
    dump(HERE/'smoke/verification.json',dict(complete=True,device='cuda',checkpoint_reloaded=True,
        real_validation_predictions_reproduced=count,patch_count=job['patches'],pamt_topk=job['topk'],pamt_weight=job['pamt']))
    print('Real GPU joint-teacher checkpoint replay verified:',count)


if __name__=='__main__':main()
