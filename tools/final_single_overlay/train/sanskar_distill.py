"""Training-only native RGB Sanskar distillation onto the home action vocabulary."""
import numpy as np
import torch
from torch.nn import functional as F
from models.v1_spatial_net import ACTION_TABLE, TELEMETRY_SIZE, RAYS, ENTITIES, mask_use
from train.sanskar_policy import ACTIONS, Policy, VITAL_SCALE


def load_teacher(filename, device):
    data = torch.load(filename, map_location="cpu", weights_only=True)
    data = data.get("model", data)
    model = Policy(use_rgb=True, critic=False)
    required = model.state_dict()
    data = {key: data[key] for key in required}
    model.load_state_dict(data, strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def distill_sanskar(teacher, states, batch, device, temperature):
    # Previous executed home buttons map to the nearest native history entry,
    # but action probabilities project only exactly matching button vectors.
    home = np.asarray(ACTION_TABLE)
    away = np.asarray(ACTIONS)
    previous_map = torch.as_tensor((home[:,None,:] != away[None,:,:]).sum(-1).argmin(-1), device=device)
    exact = (away[:,None,:] == home[None,:,:]).all(-1)
    away_ids, home_ids = np.where(exact)
    away_ids = torch.as_tensor(away_ids, device=device)
    home_ids = torch.as_tensor(home_ids, device=device)
    scale = torch.as_tensor(VITAL_SCALE, device=device)
    state = states[0]
    probs, valid = [], []
    for x, rgb, starts, domain, prev_used in zip(batch['obs'], batch['teacher_rgb'], batch['starts'],
                                                batch['teacher_domain'], batch['prev_used']):
        if state is None:
            state = teacher.initial_hidden(x.shape[0])
        state = state * (~starts)[None,:,None]
        previous = previous_map[x[:,TELEMETRY_SIZE:TELEMETRY_SIZE+len(home)].argmax(-1)]
        entities = x[:,2*RAYS:2*RAYS+ENTITIES*5].reshape(-1,ENTITIES,5)
        classes = x[:,2*RAYS+ENTITIES*5:2*RAYS+ENTITIES*6].long()
        mask = x[:,2*RAYS+ENTITIES*6:2*RAYS+ENTITIES*7].bool()
        distance = x[:,:RAYS].unsqueeze(1)
        hit = F.one_hot(x[:,RAYS:2*RAYS].long(),6).transpose(1,2)
        observation = dict(rays=torch.cat((distance,1-distance,hit),1)[None],
            entities=torch.cat((entities,F.one_hot(classes,12)),-1)[None],
            mask=mask[None],vitals=(x[:,TELEMETRY_SIZE-17:TELEMETRY_SIZE]/scale)[None],
            rgb=rgb[None])
        logits, _, state = teacher(observation, previous[None], state)
        native = (logits[0].float()/temperature).softmax(-1)
        projected = native.new_zeros((x.shape[0],len(home)))
        projected.index_add_(1, home_ids, native[:,away_ids])
        # Home actor masks consecutive USE; remove it before renormalization.
        legal = mask_use(torch.zeros_like(projected), prev_used) > -1e8
        projected *= legal
        mass = projected.sum(-1)
        eligible = ((domain == 1) | (domain == 5)) & (mass > 1e-8)
        probs.append(projected / mass.clamp_min(1e-8)[:,None])
        valid.append(eligible)
    states[0] = state
    batch['teacher_probs'] = torch.stack(probs)
    batch['teacher_valid'] = torch.stack(valid)
    del batch['teacher_rgb']
    domains=batch['teacher_domain']
    decisions=torch.stack((torch.ones_like(domains,dtype=torch.bool),batch['teacher_valid'],
                           torch.zeros_like(domains,dtype=torch.bool))).long().flatten(1)
    counts=torch.zeros((3,7),dtype=torch.long,device=device)
    return counts.scatter_add_(1,domains.reshape(1,-1).expand_as(decisions),decisions)
