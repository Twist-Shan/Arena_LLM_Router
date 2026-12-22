"""Keep all historic prompt slots and vary only the model drawing probabilities."""
from pair_design import Trial,PRIMARY,RUNS,CAP,OUT,levels,coefficients,threadpool_limits
from simulate import simulate,torch,DEVICE
if __name__=='__main__':
    with torch.inference_mode(),threadpool_limits(4):
        truth=coefficients()
        for mode in PRIMARY[:3]:
            simulate(CAP,mode,RUNS,levels(mode),truth,panel=Trial(mode),destination=OUT)
            if DEVICE=='cuda':torch.cuda.empty_cache()
