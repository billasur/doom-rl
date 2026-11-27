from pathlib import Path
import torch
from models.cross_gate import CrossGate, UNION, HOME_HISTORY, add_pixels
from models.v1_spatial_net import pack_policy
from models.commute_moe import TEMPERATURE_KEY

V1_WEIGHTS_PATH = Path(__file__).with_name("v2_weights.pt")


class DoomAgent:
    def __init__(self,observation_space,action_space,device):
        self.device=torch.device(device)
        self.spaces=(observation_space,action_space)
        self.depth=True
        torch.set_num_threads(1)
        self.model=None
        if V1_WEIGHTS_PATH.is_file():
            self.load_checkpoint(V1_WEIGHTS_PATH)

    def load_checkpoint(self,path):
        weights=torch.load(path,map_location=self.device,weights_only=True)
        self.temperature=float(weights[TEMPERATURE_KEY])
        self.model=CrossGate.from_checkpoint(*self.spaces,weights).to(self.device).eval()
        self.reset()

    def reset(self):
        self.state=None
        self.previous=0
        self.history=self.model.history()

    @torch.inference_mode()
    def act(self,observation):
        base=pack_policy(observation,self.history,True)
        x=torch.from_numpy(add_pixels(base,self.previous,observation["rgb"])).to(self.device)[None]
        experts,self.state=self.model.expert_log_probabilities(x,self.state)
        logits,_=self.model.mixture(x,experts)
        choice=(logits.argmax(-1) if self.temperature==0 else torch.multinomial((logits/self.temperature).softmax(-1),1))
        self.previous=int(choice.item())
        self.history.action=int(HOME_HISTORY[self.previous])
        return UNION[self.previous].copy()
