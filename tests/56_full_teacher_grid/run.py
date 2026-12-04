"""Reuse the verified variable-bag GPU worker, with all output rooted here."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parents[1]/'tests/55_joint_parameter_search'))
import common
common.HERE=HOME
import worker
if __name__=='__main__':worker.main()
