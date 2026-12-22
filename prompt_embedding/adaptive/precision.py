"""Independent second seed for small power differences at a one-point gain."""
from experiment import Frame,torch,threadpool_limits,METHODS,RULES,run_arm
if __name__=='__main__':
    with threadpool_limits(1),torch.inference_mode():
        f=Frame()
        for method in METHODS:
            for rule in RULES:
                run_arm(f,1.,method,rule,reps=90000,seed=6599,prefix_name='extra_')
