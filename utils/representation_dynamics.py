import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def compute_dead_neurons_and_sranks(agent,obs): 

    p_representation,v_representation, dead_neurons = agent.get_representations(obs, dead_neurons=True)
    sranks = []
    #representation이 2차원?
    cutoff = 0.01
    threshold = 1 - cutoff
    
    for representation in (p_representation,v_representation):
        feature_matrices = representation.unsqueeze(0)
    
        svals = torch.linalg.svdvals(feature_matrices)
        sval_sum = torch.sum(svals, dim=1)

        cumsum = torch.cumsum(svals, dim=1)
        threshold_crossed = cumsum >= threshold * sval_sum.unsqueeze(-1)
        srank = (~threshold_crossed).sum(dim=-1) + 1
        sranks.append(srank)
    
    return dead_neurons, sranks # [actor_srank,critic_srank]

def get_weight_norms(agent): #get weight norm of network's weight matrix
    norms = {}
    for name, param in agent.named_parameters():
        if 'weight' in name:
            norms[f"weight_norm/{name}"] = torch.norm(param.data, p=2).item()
    norms['weight_norm/total'] = sum(norms.values())
    return norms
    