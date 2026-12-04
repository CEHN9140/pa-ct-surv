"""Reuse verified comparable-pair and IPCW metrics from Test59."""
import importlib.util
from protocol import ROOT
_spec=importlib.util.spec_from_file_location('survival_metrics59',ROOT/'tests/59_teacher_interaction_value/metrics.py')
_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)
scores=_module.scores
comparable=_module.comparable
credit=_module.credit
