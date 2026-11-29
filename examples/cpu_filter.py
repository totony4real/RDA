"""Small CPU mechanics example, not a trained benchmark model."""
import torch
from rda import RollingVP, RollingFilter, forward_noise, mmps

class GaussianDenoiser(torch.nn.Module):
    def forward(self, x, t):
        return x * 0.2

torch.manual_seed(0)
sde = RollingVP(GaussianDenoiser(), (5, 1), commit_index=2)
def guidance(sde, x, times, observations):
    slots = sorted(observations)
    pred = lambda z: z[:,slots,0]
    jvp = lambda z,v: v[:,slots,0]
    target = torch.stack([observations[i] for i in slots]).expand(x.shape[0],-1)
    return mmps(sde,x,times,pred,target,jvp,.1,solver="dense",jitter=1e-4)

initial = forward_noise(sde,torch.zeros(8,5,1),sde.local_times(1/3,batch=8))
engine = RollingFilter(sde,steps=5,guidance=guidance)
for n, ensemble in engine.run(initial,{i:torch.tensor(.1*i) for i in range(10)},2,10):
    print(f"time={n} mean={ensemble.mean().item():.4f} spread={ensemble.std().item():.4f}")
