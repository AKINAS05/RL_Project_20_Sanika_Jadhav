"""
Training & Evaluation Module for Adaptive Traffic Signal Control RL System

Features:
- Multi-agent training (one DQN per intersection)
- Baseline comparison (fixed-timing, random, adaptive)
- Metrics tracking and visualization
- Model checkpointing
"""

import numpy as np
import os
import json
import time
from typing import List, Dict, Tuple
from traffic_env import MultiIntersectionEnv, TrafficIntersection
from dqn_agent import DQNAgent


# ═══════════════════════════════════════════════════════════════════════════════
# BASELINE CONTROLLERS (for comparison)
# ═══════════════════════════════════════════════════════════════════════════════

class FixedTimingController:
    """Traditional fixed-cycle traffic signal (30s green per phase)"""
    def __init__(self, cycle_length: int = 30):
        self.cycle = cycle_length
        self.timer = 0

    def select_action(self, state, training=False) -> int:
        self.timer += 1
        if self.timer >= self.cycle:
            self.timer = 0
            return 1  # switch
        return 0  # keep


class WebsterController:
    """
    Webster's optimized fixed-cycle controller.
    Computes optimal cycle length based on saturation flows.
    """
    def __init__(self, lost_time: int = 4, saturation_flow: float = 0.4):
        self.lost_time = lost_time
        self.sat = saturation_flow
        self.timer = 0
        self.optimal_cycle = 30

    def update_cycle(self, state):
        """Estimate optimal cycle from current queue state"""
        queues = state[:8]
        total_flow = np.sum(queues)
        if total_flow > 0:
            Y = total_flow * self.sat
            if Y < 1.0:
                self.optimal_cycle = int((1.5 * self.lost_time + 5) / (1 - Y))
                self.optimal_cycle = max(20, min(120, self.optimal_cycle))

    def select_action(self, state, training=False) -> int:
        self.update_cycle(state)
        self.timer += 1
        if self.timer >= self.optimal_cycle // 4:
            self.timer = 0
            return 1
        return 0


class ActuatedController:
    """
    Vehicle-actuated controller: extends green if vehicles present,
    switches when queue is low. Simple but effective baseline.
    """
    def __init__(self, min_green=10, max_green=60, gap=5):
        self.min_green = min_green
        self.max_green = max_green
        self.gap = gap
        self.timer = 0

    def select_action(self, state, training=False) -> int:
        queues = state[:8]
        self.timer += 1
        # Switch if min green elapsed and queue is low
        if self.timer >= self.min_green:
            current_phase_queue = np.mean(queues[:4])  # simplified
            if current_phase_queue < 0.1 or self.timer >= self.max_green:
                self.timer = 0
                return 1
        return 0


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS TRACKER
# ═══════════════════════════════════════════════════════════════════════════════

class MetricsTracker:
    def __init__(self):
        self.episode_rewards: List[float] = []
        self.episode_throughputs: List[float] = []
        self.episode_waiting: List[float] = []
        self.episode_avg_queues: List[float] = []
        self.episode_losses: List[float] = []

    def record_episode(self, reward, throughput, waiting, avg_queue, loss=0.0):
        self.episode_rewards.append(reward)
        self.episode_throughputs.append(throughput)
        self.episode_waiting.append(waiting)
        self.episode_avg_queues.append(avg_queue)
        self.episode_losses.append(loss)

    def moving_average(self, data, window=50):
        if len(data) < window:
            return np.array(data)
        return np.convolve(data, np.ones(window)/window, mode='valid')

    def summary(self, last_n=100) -> Dict:
        n = min(last_n, len(self.episode_rewards))
        return {
            'mean_reward': np.mean(self.episode_rewards[-n:]),
            'mean_throughput': np.mean(self.episode_throughputs[-n:]),
            'mean_waiting': np.mean(self.episode_waiting[-n:]),
            'mean_avg_queue': np.mean(self.episode_avg_queues[-n:]),
            'mean_loss': np.mean(self.episode_losses[-n:]),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def train(
    n_episodes: int = 500,
    max_steps: int = 1000,
    n_intersections: int = 4,
    save_dir: str = 'models',
    log_interval: int = 50,
    verbose: bool = True,
) -> Tuple[List[DQNAgent], MetricsTracker]:
    """
    Train DQN agents for multi-intersection adaptive traffic signal control.

    Args:
        n_episodes: Number of training episodes
        max_steps: Max steps per episode (simulated seconds)
        n_intersections: Number of intersections to control
        save_dir: Directory to save model checkpoints
        log_interval: Print progress every N episodes
        verbose: Print training progress

    Returns:
        Trained agents, metrics tracker
    """
    os.makedirs(save_dir, exist_ok=True)

    env = MultiIntersectionEnv(n_intersections)
    agents = [DQNAgent(state_size=14, action_size=2) for _ in range(n_intersections)]
    tracker = MetricsTracker()

    best_reward = -np.inf
    start_time = time.time()

    if verbose:
        print("=" * 70)
        print("  ADAPTIVE TRAFFIC SIGNAL CONTROL — REINFORCEMENT LEARNING")
        print("=" * 70)
        print(f"  Intersections : {n_intersections}")
        print(f"  Episodes      : {n_episodes}")
        print(f"  Steps/Episode : {max_steps}")
        print(f"  Algorithm     : Double Dueling DQN + PER")
        print("=" * 70)

    for episode in range(1, n_episodes + 1):
        states = env.reset()
        ep_rewards = [0.0] * n_intersections
        ep_throughput = 0
        ep_waiting = 0
        ep_queues = []
        ep_losses = []

        for step in range(max_steps):
            # Each agent selects an action
            actions = [agents[i].select_action(states[i]) for i in range(n_intersections)]

            # Environment step
            next_states, rewards, dones, infos = env.step(actions)

            # Store transitions and learn
            for i in range(n_intersections):
                agents[i].store(states[i], actions[i], rewards[i], next_states[i], dones[i])
                loss = agents[i].learn()
                if loss > 0:
                    ep_losses.append(loss)
                ep_rewards[i] += rewards[i]

            # Collect info from first intersection for metrics
            ep_throughput += infos[0]['throughput']
            ep_queues.append(infos[0]['avg_queue'])

            states = next_states

            if all(dones):
                break

        # Episode metrics
        total_ep_reward = np.mean(ep_rewards)
        ep_waiting = np.mean([env.intersections[i].total_waiting_time for i in range(n_intersections)])
        ep_avg_queue = np.mean(ep_queues) if ep_queues else 0
        ep_avg_loss = np.mean(ep_losses) if ep_losses else 0

        tracker.record_episode(total_ep_reward, ep_throughput, ep_waiting, ep_avg_queue, ep_avg_loss)

        # Save best model
        if total_ep_reward > best_reward:
            best_reward = total_ep_reward
            for i, agent in enumerate(agents):
                agent.save(f'{save_dir}/best_agent_{i}.pth')

        # Periodic checkpoint
        if episode % 100 == 0:
            for i, agent in enumerate(agents):
                agent.save(f'{save_dir}/checkpoint_ep{episode}_agent{i}.pth')

        # Logging
        if verbose and episode % log_interval == 0:
            elapsed = time.time() - start_time
            summary = tracker.summary(last_n=log_interval)
            eps = agents[0].epsilon
            print(f"  Ep {episode:4d}/{n_episodes} | "
                  f"Reward: {summary['mean_reward']:8.1f} | "
                  f"Throughput: {summary['mean_throughput']:6.0f} | "
                  f"Queue: {summary['mean_avg_queue']:4.1f} | "
                  f"ε: {eps:.3f} | "
                  f"Loss: {summary['mean_loss']:.4f} | "
                  f"Time: {elapsed:.0f}s")

    if verbose:
        print("\n" + "=" * 70)
        final = tracker.summary(last_n=100)
        print("  TRAINING COMPLETE")
        print(f"  Final Mean Reward      : {final['mean_reward']:.2f}")
        print(f"  Final Mean Throughput  : {final['mean_throughput']:.0f} vehicles/ep")
        print(f"  Final Avg Queue Length : {final['mean_avg_queue']:.2f} vehicles")
        print(f"  Total Time             : {time.time()-start_time:.0f}s")
        print("=" * 70)

    return agents, tracker


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_controllers(
    n_eval_episodes: int = 10,
    max_steps: int = 1000,
    trained_agents: List[DQNAgent] = None,
) -> Dict:
    """
    Compare all controllers on a standardized test environment.

    Controllers:
    - DQN (trained RL agent)
    - Fixed timing (30s)
    - Webster optimized
    - Vehicle-actuated
    - Random
    """
    controllers = {
        'DQN (Ours)': trained_agents,
        'Fixed Timing (30s)': [FixedTimingController(30) for _ in range(4)],
        'Webster Optimized': [WebsterController() for _ in range(4)],
        'Vehicle Actuated': [ActuatedController() for _ in range(4)],
        'Random': None,
    }

    results = {}

    for name, agents in controllers.items():
        env = MultiIntersectionEnv(4)
        ep_rewards, ep_throughputs, ep_waitings, ep_queues = [], [], [], []

        for ep in range(n_eval_episodes):
            states = env.reset()
            ep_r, ep_t = 0.0, 0
            step_queues = []

            for step in range(max_steps):
                if agents is None:
                    actions = [np.random.randint(0, 2) for _ in range(4)]
                elif name == 'DQN (Ours)' and agents is not None:
                    actions = [agents[i].select_action(states[i], training=False) for i in range(4)]
                else:
                    actions = [agents[i].select_action(states[i]) for i in range(4)]

                next_states, rewards, dones, infos = env.step(actions)
                ep_r += np.mean(rewards)
                ep_t += infos[0]['throughput']
                step_queues.append(infos[0]['avg_queue'])
                states = next_states
                if all(dones):
                    break

            ep_rewards.append(ep_r)
            ep_throughputs.append(ep_t)
            ep_waitings.append(np.mean([env.intersections[i].total_waiting_time for i in range(4)]))
            ep_queues.append(np.mean(step_queues))

        results[name] = {
            'reward': np.mean(ep_rewards),
            'reward_std': np.std(ep_rewards),
            'throughput': np.mean(ep_throughputs),
            'waiting_time': np.mean(ep_waitings),
            'avg_queue': np.mean(ep_queues),
        }

    return results


def print_comparison_table(results: Dict):
    """Print a formatted comparison table"""
    print("\n" + "═" * 80)
    print("  CONTROLLER PERFORMANCE COMPARISON")
    print("═" * 80)
    print(f"  {'Controller':<25} {'Reward':>10} {'Throughput':>12} {'Avg Queue':>10} {'Wait Time':>12}")
    print("─" * 80)

    for name, metrics in results.items():
        print(f"  {name:<25} "
              f"{metrics['reward']:>10.1f} "
              f"{metrics['throughput']:>12.0f} "
              f"{metrics['avg_queue']:>10.2f} "
              f"{metrics['waiting_time']:>12.0f}")

    print("═" * 80)

    # Highlight improvements
    if 'DQN (Ours)' in results and 'Fixed Timing (30s)' in results:
        dqn = results['DQN (Ours)']
        fixed = results['Fixed Timing (30s)']
        t_improve = (dqn['throughput'] - fixed['throughput']) / max(fixed['throughput'], 1) * 100
        q_improve = (fixed['avg_queue'] - dqn['avg_queue']) / max(fixed['avg_queue'], 1) * 100
        w_improve = (fixed['waiting_time'] - dqn['waiting_time']) / max(fixed['waiting_time'], 1) * 100
        print(f"\n  DQN vs Fixed Timing improvements:")
        print(f"    Throughput  : +{t_improve:+.1f}%")
        print(f"    Avg Queue   : {-q_improve:+.1f}% (lower is better)")
        print(f"    Waiting Time: {-w_improve:+.1f}% (lower is better)")
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # Quick training run (reduce episodes for testing; 500+ recommended for full training)
    trained_agents, metrics = train(
        n_episodes=200,
        max_steps=500,
        n_intersections=4,
        log_interval=25,
        verbose=True,
    )

    # Compare with baselines
    print("\nEvaluating all controllers...")
    results = evaluate_controllers(
        n_eval_episodes=5,
        max_steps=500,
        trained_agents=trained_agents,
    )
    print_comparison_table(results)

    # Save metrics
    metrics_data = {
        'rewards': metrics.episode_rewards,
        'throughputs': metrics.episode_throughputs,
        'waiting_times': metrics.episode_waiting,
        'avg_queues': metrics.episode_avg_queues,
        'losses': metrics.episode_losses,
    }
    with open('training_metrics.json', 'w') as f:
        json.dump(metrics_data, f)
    print("Metrics saved to training_metrics.json")
