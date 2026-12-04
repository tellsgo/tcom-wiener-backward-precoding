# Convenience wrapper created after the recorded run; frozen implementation is in shared/src.
import pathlib,sys
R=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'shared/src'))
import experiment
if __name__=='__main__': experiment.main('V1')
