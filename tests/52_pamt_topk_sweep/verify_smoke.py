"""Reload smoke checkpoint and reproduce saved patient predictions on GPU."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from run import HERE, COHORT, FEATURES, VariableTeacher, dataset

torch.set_num_threads(1)
base=HERE/'smoke'
checkpoint=base/'checkpoints/topk_2/fold_0'
model=VariableTeacher(**yaml.safe_load((checkpoint/'model_config.yaml').read_text())).cuda().eval()
model.load_state_dict(torch.load(checkpoint/'best_model.pth',weights_only=True,map_location='cuda'))
cohort=dataset.load_radiomics_cohort(COHORT)
features=dataset.load_radiomics_features(FEATURES,cohort)
scaled=joblib.load(checkpoint/'preprocessor.joblib').transform(features).astype(np.float32)
saved=pd.read_csv(base/'results/topk_2/fold_0/val_predictions.csv',dtype={'case_id':str}).set_index('case_id')
risks=[]
with torch.no_grad():
    for i,row in cohort[cohort.split==0].iterrows():
        ct=torch.tensor(scaled[i:i+1],device='cuda')
        pa=dataset.load_path_feature(row.pa_path,1280).unsqueeze(0).cuda()
        risk=float(model(ct,pa)[0].item())
        np.testing.assert_allclose(risk,saved.loc[row.case_id,'risk_score'],atol=1e-6,rtol=1e-6)
        risks.append(risk)
(base/'verification.json').write_text(json.dumps(dict(checkpoint_reloaded=True,
    validation_predictions_reproduced=len(risks),device='cuda')))
print('Smoke GPU checkpoint replay verified:',len(risks))
