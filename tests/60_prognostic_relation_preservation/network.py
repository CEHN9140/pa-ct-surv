"""Reuse exactly Test58-B; references never initialize a fusion parameter."""
import importlib.util
from protocol import ROOT

_spec=importlib.util.spec_from_file_location('matched_teacher58',ROOT/'tests/58_teacher_information_path/models.py')
_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)
MatchedTeacher=_module.MatchedTeacher


def build_teacher(input_dim,groups):
    return MatchedTeacher(input_dim=input_dim,variant='B',fusion_type='crossattention',dropout=.25,
                          pa_model='abmil',pa_l2_normalize=False,feature_groups=groups)
