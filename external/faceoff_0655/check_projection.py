import importlib.util
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
work=here/"gate-r2"
sys.path.insert(0,str(work))
import numpy as np
import torch
from doom_env import observation_space,action_space
from submission.agent import DoomAgent
from models.cross_gate import UNION,HOME_HISTORY,add_pixels
from models.v1_spatial_net import ACTION_TABLE,pack_policy
from models.sanskar_policy import ACTIONS,obs_to_tensor
agent=DoomAgent(observation_space(),action_space(),"cpu")
agent.load_checkpoint(work/"out/final_weights.pt")
model=agent.model
a=observation_space()
a.seed(71)
assert len(UNION)==len(set(map(tuple,ACTION_TABLE))|set(map(tuple,ACTIONS)))==23
assert np.array_equal(UNION[model.home_columns],ACTION_TABLE)
assert np.array_equal(UNION[model.away_columns],ACTIONS)
hidden=None
state=None
history=model.history()
with torch.inference_mode():
    for i,previous in enumerate((0,11,12,22,19,0)):
        ob=a.sample()
        # Valid contract inputs with finite in-game vitals.
        ob["vitals"][:]=0
        history.action=int(HOME_HISTORY[previous]) if i else None
        x=torch.from_numpy(add_pixels(pack_policy(ob,history,True),previous,ob["rgb"]))[None]
        probs,new=model.expert_log_probabilities(x,state)
        assert probs.shape==(1,3,23)
        torch.testing.assert_close(probs.sum(-1),torch.ones(1,3))
        teammate=model.experts[2]
        encoded={k:v[None,None] for k,v in obs_to_tensor(ob,True).items()}
        prev=model.away_history[previous].reshape(1,1)
        logit,_,hidden=teammate(encoded,prev,teammate.initial_hidden() if hidden is None else hidden)
        torch.testing.assert_close(new[2],hidden)
        torch.testing.assert_close(probs[:,2,model.away_columns],(logit[0]/.8).softmax(-1))
        for j,expert in enumerate(model.experts[:2]):
            stop=392+int(expert.visit_bias is not None)
            from models.commute_moe import GATE_WIDTH
            h=x[:,:GATE_WIDTH+int(expert.visit_bias is not None)]
            if expert.depth_encoder is not None:
                h=torch.cat((h,x[:,model.previous_column-256:model.previous_column]),dim=-1)
            logits,_,_,expected=expert(h,state[j] if state is not None else None)
            torch.testing.assert_close(new[j].hidden,expected.hidden)
            torch.testing.assert_close(probs[:,j,model.home_columns],(logits/model.temperatures[j]).softmax(-1))
        model.gate[-1].bias[:3]=-40
        model.gate[-1].bias[i%3]=40
        result=model.mixture(x,probs)[0].softmax(-1)
        if UNION[previous,7]:
            assert result[:,UNION[:,7].astype(bool)].sum()==0
        assert result.isfinite().all()
        state=new
print("23 unique nine-button actions; all three recurrent states, native projected probabilities, route switches and blended USE mask passed")
