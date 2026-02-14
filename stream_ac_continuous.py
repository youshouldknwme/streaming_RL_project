import os, pickle, argparse
import torch
import numpy as np
import torch.nn as nn
import gymnasium as gym
import torch.nn.functional as F
import MetaWorld20_10
import wandb
from utils.representation_dynamics import *
from torch.distributions import Normal
from optim import ObGD as Optimizer
from time_wrapper import AddTimeInfo
from normalization_wrappers import NormalizeObservation, ScaleReward
from sparse_init import sparse_init

def initialize_weights(m):
    if isinstance(m, nn.Linear):
        sparse_init(m.weight, sparsity=0.9)
        m.bias.data.fill_(0.0)

class Actor(nn.Module):
    def __init__(self, n_obs=11, n_actions=3, hidden_size=128):
        super(Actor, self).__init__()
        self.fc_layer   = nn.Linear(n_obs, hidden_size)
        self.hidden_layer = nn.Linear(hidden_size, hidden_size)
        self.linear_mu = nn.Linear(hidden_size, n_actions)
        self.linear_std = nn.Linear(hidden_size, n_actions)
        self.apply(initialize_weights)

    def forward(self, x):
        x = self.fc_layer(x)
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        x = self.hidden_layer(x)
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        mu = self.linear_mu(x)
        pre_std = self.linear_std(x)
        std = F.softplus(pre_std)
        return mu, std
    
    def get_representation(self,x,dead_neurons = False, per_layer = False):
        collected = []
        
        x = self.fc_layer(x)
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        if dead_neurons or per_layer : collected.append(('Actor_fc',x.clone().detach()))

        x = self.hidden_layer(x)
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        if dead_neurons or per_layer : collected.append(('Actor_hidden',x.clone().detach()))
        
        #mu = self.linear_mu(x)
        #if dead_neurons or per_layer : collected.append(('Actor_mu',mu.clone().detath()))

        #pre_std = self.linear_std(x)
        #std = F.softplus(pre_std)
        #if dead_neurons or per_layer : collected.append(('Actor_std',std.clone().detach()))
        
        if per_layer or dead_neurons:
            return x, dict(collected)
        return x
    
class Critic(nn.Module):
    def __init__(self, n_obs=11, hidden_size=128):
        super(Critic, self).__init__()
        self.fc_layer   = nn.Linear(n_obs, hidden_size)
        self.hidden_layer  = nn.Linear(hidden_size, hidden_size)
        self.linear_layer  = nn.Linear(hidden_size, 1)
        self.apply(initialize_weights)

    def forward(self, x):
        x = self.fc_layer(x)
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        x = self.hidden_layer(x)      
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        return self.linear_layer(x)
    
    def get_representation(self,x,dead_neurons = False, per_layer = False):
        collected = []
        
        x = self.fc_layer(x)
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        if dead_neurons or per_layer : collected.append(('Critic_fc',x.clone().detach()))

        x = self.hidden_layer(x)
        x = F.layer_norm(x, x.size())
        x = F.leaky_relu(x)
        if dead_neurons or per_layer : collected.append(('Critic_hidden',x.clone().detach()))
        
        #x = self.linear_layer(x)
        #if dead_neurons or per_layer : collected.append(('Critic_final',x.clone().detach()))
         
        if per_layer or dead_neurons:
            return x, dict(collected)
        return x
    
class StreamAC(nn.Module):
    def __init__(self, n_obs=11, n_actions=3, hidden_size=128, lr=1.0, gamma=0.99, lamda=0.8, kappa_policy=3.0, kappa_value=2.0):
        super(StreamAC, self).__init__()
        self.gamma = gamma
        self.policy_net = Actor(n_obs=n_obs, n_actions=n_actions, hidden_size=hidden_size)
        self.value_net = Critic(n_obs=n_obs, hidden_size=hidden_size)
        self.optimizer_policy = Optimizer(self.policy_net.parameters(), lr=lr, gamma=gamma, lamda=lamda, kappa=kappa_policy)
        self.optimizer_value = Optimizer(self.value_net.parameters(), lr=lr, gamma=gamma, lamda=lamda, kappa=kappa_value)

    def pi(self, x):
        return self.policy_net(x)

    def v(self, x):
        return self.value_net(x)

    def sample_action(self, s):
        x = torch.from_numpy(s).float()
        mu, std = self.pi(x)
        dist = Normal(mu, std)
        return dist.sample().numpy()

    def update_params(self, s, a, r, s_prime, done, entropy_coeff, overshooting_info=False):
        done_mask = 0 if done else 1
        s, a, r, s_prime, done_mask = torch.tensor(np.array(s), dtype=torch.float), torch.tensor(np.array(a)), \
                                         torch.tensor(np.array(r)), torch.tensor(np.array(s_prime), dtype=torch.float), \
                                         torch.tensor(np.array(done_mask), dtype=torch.float)

        v_s, v_prime = self.v(s), self.v(s_prime)
        td_target = r + self.gamma * v_prime * done_mask
        delta = td_target - v_s

        mu, std = self.pi(s)
        dist = Normal(mu, std)

        log_prob_pi = -(dist.log_prob(a)).sum()
        value_output = -v_s
        entropy_pi = -entropy_coeff * dist.entropy().sum() * torch.sign(delta).item()
        self.optimizer_value.zero_grad()
        self.optimizer_policy.zero_grad()
        value_output.backward()
        (log_prob_pi + entropy_pi).backward()
        self.optimizer_policy.step(delta.item(), reset=done)
        self.optimizer_value.step(delta.item(), reset=done)

        if overshooting_info:
            v_s, v_prime = self.v(s), self.v(s_prime)
            td_target = r + self.gamma * v_prime * done_mask
            delta_bar = td_target - v_s
            if torch.sign(delta_bar * delta).item() == -1:
                print("Overshooting Detected!")
    
    def get_representations(self,s,dead_neurons = False, per_layer = False): #이때는 s가 batch 단위
        s = torch.tensor(np.array(s),dtype=torch.float)
        if per_layer:
            p_representation,p_neurons = self.policy_net.get_representation(s, dead_neurons, per_layer)
            v_representation, v_neurons = self.value_net.get_representation(s, dead_neurons, per_layer)
            return p_representation,v_representation, {**p_neurons,**v_neurons}

        if dead_neurons:
            p_representation,p_neurons = self.policy_net.get_representation(s, dead_neurons, per_layer)
            v_representation, v_neurons = self.value_net.get_representation(s, dead_neurons, per_layer)
            return p_representation,v_representation, self.calculate_dead_neurons({**p_neurons,**v_neurons})

        p_representation = self.policy_net.get_representation(s, dead_neurons, per_layer)
        v_representation = self.value_net.get_representation(s, dead_neurons, per_layer)
        return p_representation,v_representation

    
    def calculate_dead_neurons(self,neurons):
        total = {'Actor':0, 'Critic' : 0}
        dead = {'Actor':0, 'Critic' : 0}

        for layer,ns in neurons.items(): #
            score = ns.mean(dim=0)
            mask = score <= 0.0
            layer_name = layer.split("_")[0]
            total[layer_name] += torch.numel(mask)
            dead[layer_name] += mask.sum().item()

        fraction_dead = {
            "dead_neurons/Policy": dead["Actor"] / total["Actor"] * 100 if total["Actor"] > 0 else 0,
            "dead_neurons/Value": dead["Critic"] / total["Critic"] * 100 if total["Critic"] > 0 else 0
        }
        return fraction_dead
    



def main(env_name, seed, lr, gamma, lamda, total_steps, entropy_coeff, kappa_policy, kappa_value, debug, overshooting_info, render=False):
    success_buffer,logging_buffer = [],[]
    
    torch.manual_seed(seed); np.random.seed(seed)
    env = gym.make(env_name, render_mode='human') if render else gym.make(env_name)
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.ClipAction(env)
    env = ScaleReward(env, gamma=gamma)
    env = NormalizeObservation(env)
    env = AddTimeInfo(env)
    agent = StreamAC(n_obs=env.observation_space.shape[0], n_actions=env.action_space.shape[0], lr=lr, gamma=gamma, lamda=lamda, kappa_policy=kappa_policy, kappa_value=kappa_value)
    if debug:
        print("seed: {}".format(seed), "env: {}".format(env.spec.id))
    returns, term_time_steps = [], []
    s, _ = env.reset(seed=seed) #(40,)
    for t in range(1, total_steps+1):
        a = agent.sample_action(s)
        s_prime, r, terminated, truncated, info = env.step(a)
        agent.update_params(s, a, r, s_prime,  terminated or truncated, entropy_coeff, overshooting_info)
        old_s = s
        s = s_prime
        
        if (t+99) % (total_steps//50) < 100: #딱 100개? -99 ~ 0
        #if t <= 100:
            logging_buffer.append(old_s)
            if t % (total_steps//50) == 0:
            #if t%100 == 0:
                logging_buffer = torch.tensor(np.array(logging_buffer), dtype=torch.float)
                dead_neurons, sranks = compute_dead_neurons_and_sranks(agent,logging_buffer)
                weight_norms = get_weight_norms(agent)
                
                #print(dead_neurons)
                #print(sranks)
                #print(weight_norms)
                wandb.log(dead_neurons,step=t)
                wandb.log({'srank/Policy':sranks[0].item(), 'srank/Value':sranks[1].item()},step=t)
                wandb.log(weight_norms,step=t)
                logging_buffer = []
        
        if terminated or truncated:
            success = info.get('success')
            success_buffer.append(success)
            if len(success_buffer) == 100:
                avg_success_rate = sum(success_buffer) / len(success_buffer)    
                #writer.add_scalar("Success_Rate_{}_max_length150_intialization".format(env_name), avg_success_rate, t)
                wandb.log({"avg_success_rate" : avg_success_rate},step=t)
                success_buffer = []
            if debug:
                success_status = "SUCCESS" if success > 0.5 else "FAILED"
                print("Episodic Return: {}, Status : {}, Time Step {}".format(info['episode']['r'], success_status, t))
            returns.append(info['episode']['r'])
            term_time_steps.append(t)
            terminated, truncated = False, False
            s, _ = env.reset()
        if t % (total_steps//10) == 0:
                success_buffer = []
                #agent = StreamAC(n_obs=env.observation_space.shape[0], n_actions=env.action_space.shape[0], lr=lr, gamma=gamma, lamda=lamda, kappa_policy=kappa_policy, kappa_value=kappa_value)
                wandb.log({"avg_success_rate" : 0},step=t)
        s = s_prime
    env.close()
    wandb.finish()
    save_dir = "data_stream_ac_{}_lr{}_gamma{}_lamda{}_entropy_coeff{}".format(env.spec.id, lr, gamma, lamda, entropy_coeff)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    with open(os.path.join(save_dir, "seed_{}.pkl".format(seed)), "wb") as f:
        pickle.dump((returns, term_time_steps, env_name), f)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stream AC(λ)')
    parser.add_argument('--env_name', type=str, default='HalfCheetah-v4')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--lamda', type=float, default=0.8)
    parser.add_argument('--total_steps', type=int, default=2_000_000)
    parser.add_argument('--entropy_coeff', type=float, default=0.01)
    parser.add_argument('--kappa_policy', type=float, default=3.0)
    parser.add_argument('--kappa_value', type=float, default=2.0)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--overshooting_info', action='store_true')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--max_step_per_episode',type=int,default=150)
    args = parser.parse_args()
    wandb.init(project="{}".format(args.env_name),name="1st",reinit = True)
    wandb.config.update(args)
    main(args.env_name, args.seed, args.lr, args.gamma, args.lamda, args.total_steps, args.entropy_coeff, args.kappa_policy, args.kappa_value, args.debug, args.overshooting_info, args.render)
