import wandb
import os
import time
import argparse
from tqdm import tqdm


import numpy as np
import random
import torch
import gymnasium as gym

from sac.replay_buffer import ReplayBuffer
from sac.agent import Agent


#helper functions
def make_run_dir(base_dir: str, exp_name: str, env_id: str, seed: int):
    ts       = time.strftime("%Y%m%d_%H%M%S")
    run_name = f"{exp_name}__seed{seed}__{ts}"
    env_dir  = os.path.join(base_dir, env_id)
    os.makedirs(env_dir, exist_ok=True)
    run_path = os.path.join(env_dir, run_name)
    os.makedirs(run_path, exist_ok=True)

    return run_name, run_path

def set_seed(seed:int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def reset_env(env, seed=None):
    obs, info = env.reset(seed=seed) if seed is not None else env.reset()
    return obs

def step_env(env, a):
    obs, r, terminated, truncated, info = env.step(a)
    done_env       = bool(terminated) or bool(truncated)
    done_bootstrap = bool(terminated)
    return obs, float(r), done_env, done_bootstrap

def get_action_bounds(env):
    low  = env.action_space.low.astype(np.float32)
    high = env.action_space.high.astype(np.float32)
    return low, high

def tanh_to_action(a_tanh, low, high) -> np.ndarray:
    return low + (a_tanh + 1.0) * 0.5 * (high - low)

@torch.no_grad()
def evaluate(agent, env_id: str, seed: int, device, eval_episodes: int, deterministic: bool):
    env = gym.make(env_id)
    low, high = get_action_bounds(env)

    returns = []
    
    for k in range(eval_episodes):
        s = reset_env(env, seed=seed + k)

        done = False
        ep_ret = 0.0

        while not done:
            s_t = torch.as_tensor(s, dtype=torch.float32, device=device)
            a_tanh_t = agent.actor.action(s_t, deterministic=deterministic)
            a_tanh = a_tanh_t.detach().cpu().numpy().reshape(-1).astype(np.float32)

            a_env = tanh_to_action(a_tanh, low, high)
            s, r, done_env, _ = step_env(env, a_env) 

            ep_ret += r
            done = done_env

        returns.append(ep_ret)

    env.close()
    return float(np.mean(returns))



def main():
    # must specify "env_id" "seed" "tau if hard update" "updates_per_step if humanoid" "target_update if hard"
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", type=str, required=True, choices=["Hopper-v5","Walker2d-v5","HalfCheetah-v5","Ant-v5","Humanoid-v5"]) 
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--exp_name", type=str, default="sac")
    p.add_argument("--run_dir", type=str, default="runs")
    p.add_argument("--wandb_project", type=str, default="sac")
    p.add_argument("--wandb_entity", type=str, default=None)
    p.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])

    p.add_argument("--hidden_dim", type=int, default=256) 
    p.add_argument("--lr", type=float, default=0.0003) 
    p.add_argument("--gamma", type=float, default=0.99) 
    p.add_argument("--tau", type=float, default=0.005) 
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--reward_scale", type=float, default=1.0)

    p.add_argument("--total_steps", type=int, default=3000000)   
    p.add_argument("--start_steps", type=int, default=25000)

    p.add_argument("--update_after", type=int, default=1000)   
    p.add_argument("--update_every", type=int, default=1)       
    p.add_argument("--updates_per_step", type=int, default=1)

    p.add_argument("--target_update", type=str, default="soft", choices=["soft", "hard"])
    p.add_argument("--hard_target_update_interval", type=int, default=1000) 

    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--eval_every", type=int, default=10000)        
    p.add_argument("--eval_episodes", type=int, default=10)
    
    args = p.parse_args()

    # initialize
    run_name, run_path = make_run_dir(args.run_dir, args.exp_name, args.env_id, args.seed)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # wandb setup
    if args.wandb_mode != "disabled":
        wandb_dir = os.path.join("wandb", args.env_id)
        os.makedirs(wandb_dir, exist_ok=True)
        wandb.init(project=args.wandb_project, 
                   entity=args.wandb_entity, 
                   name=run_name, 
                   group = f"{args.exp_name}__{args.env_id}__steps{args.total_steps}__rs{args.reward_scale}__tau{args.tau}",
                   tags=[args.env_id, args.exp_name], 
                   config=vars(args), 
                   dir=wandb_dir, 
                   mode=args.wandb_mode)
    
    # create env and assert dim / action bound
    gym.spec(args.env_id)
    env = gym.make(args.env_id)
    obs = reset_env(env, seed=args.seed)

    assert isinstance(obs, np.ndarray)
    assert obs.ndim == 1
    s_dim = int(obs.shape[0])

    assert isinstance(env.action_space, gym.spaces.Box)
    assert env.action_space.shape is not None
    assert len(env.action_space.shape) == 1
    a_dim = int(env.action_space.shape[0])

    low, high = get_action_bounds(env)

    # buffer and agent setup
    buffer = ReplayBuffer(capacity=1000000, s_dim=s_dim, a_dim=a_dim)
    agent  = Agent(device=device, s_dim=s_dim, a_dim=a_dim, hidden_dim=args.hidden_dim, lr=args.lr, gamma=args.gamma, tau=args.tau, alpha=args.alpha)

    # env logic
    global_step = 0
    grad_step   = 0
    s           = obs
    ep_return   = 0.0
    ep_len      = 0
    ep_idx      = 0

    with tqdm(total=args.total_steps, desc=f"Training {args.env_id}", unit="step") as pbar:
        while global_step < args.total_steps:

            # for 'start_steps', uniform sampling
            if global_step < args.start_steps:
                a_tanh = np.random.uniform(low=-1.0, high=1.0, size=(a_dim,)).astype(np.float32)
            else:
                s_t    = torch.as_tensor(s, dtype=torch.float32, device=device)
                a_t    = agent.actor.action(s_t, deterministic=False)
                a_tanh = a_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
            
            a_env = tanh_to_action(a_tanh, low, high)

            s_prime, r, done_env, done_bootstrap = step_env(env, a_env)
            r = r * args.reward_scale
            buffer.add(s, a_tanh, r,s_prime, done_bootstrap)

            # update
            if global_step >= max(args.update_after, args.start_steps):
                if(global_step % args.update_every) == 0:
                    for i in range(args.updates_per_step):
                        if len(buffer) < args.batch_size:
                            break

                        agent.update(buffer, args.batch_size)
                        grad_step += 1

                        if args.target_update == "hard":
                            if (grad_step % args.hard_target_update_interval) == 0:
                                agent.hard_v_target_update()
                        else:
                            agent.soft_v_target_update()

            ep_return += r; ep_len += 1; global_step += 1; s = s_prime
            pbar.update(1)

            # eval every 10000
            if global_step % args.eval_every == 0 and args.wandb_mode != "disabled":
                ret_det  = evaluate(agent, args.env_id, args.seed, device, args.eval_episodes, deterministic=True)
                ret_stoch= evaluate(agent, args.env_id, args.seed, device, args.eval_episodes, deterministic=False)
                wandb.log({
                    "env_steps": global_step,
                    "eval/return_deterministic": ret_det,
                    "eval/return_stochastic": ret_stoch,
                }, step=global_step)


            # log when episode ends
            if done_env:
                if args.wandb_mode != "disabled":
                    wandb.log(
                        {
                            "env_steps"           : global_step,
                            "train/episode_return": ep_return,
                            "train/episode_len"   : ep_len,
                            "train/buffer_size"   : len(buffer),
                        },
                        step=global_step,
                    )

                s = reset_env(env)  
                ep_return = 0.0
                ep_len = 0

    env.close()

    # end wandb
    if args.wandb_mode != "disabled": 
        wandb.finish()

if __name__ == "__main__":
    main()