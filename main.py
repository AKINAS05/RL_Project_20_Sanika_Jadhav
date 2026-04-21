"""
main.py — Adaptive Traffic Signal Control using Reinforcement Learning
========================================================================

Run this file to:
  1. Train DQN agents on a 4-intersection environment
  2. Evaluate against Fixed Timing, Webster, and Vehicle-Actuated baselines
  3. Generate all plots (training curves, comparison, phase heatmap, snapshot)

Usage:
    python main.py                   # full training (200 episodes)
    python main.py --quick           # 50-episode demo
    python main.py --eval-only       # evaluation only (loads saved models)

Requirements:
    pip install numpy matplotlib
    pip install torch               # optional but strongly recommended
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from train_evaluate import train, evaluate_controllers, print_comparison_table
from visualize import (
    plot_training_curves, plot_comparison,
    visualize_multi_intersection, plot_phase_heatmap
)
from dqn_agent import DQNAgent, TORCH_AVAILABLE


def main():
    parser = argparse.ArgumentParser(description='Adaptive Traffic Signal Control — RL')
    parser.add_argument('--quick', action='store_true',
                        help='Quick demo: 50 episodes, 300 steps/ep')
    parser.add_argument('--eval-only', action='store_true',
                        help='Skip training, load saved models')
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--steps', type=int, default=500)
    args = parser.parse_args()

    print("\n" + "█" * 70)
    print("█  ADAPTIVE TRAFFIC SIGNAL CONTROL — RL SYSTEM")
    print("█  Double Dueling DQN + Prioritized Experience Replay")
    print("█" * 70)
    print(f"\n  PyTorch available : {'✓ YES (GPU-accelerated)' if TORCH_AVAILABLE else '✗ NO  (numpy fallback)'}")
    print(f"  Episodes          : {50 if args.quick else args.episodes}")
    print(f"  Steps/Episode     : {300 if args.quick else args.steps}")
    print(f"  Intersections     : 4")
    print()

    # ── Training ──────────────────────────────────────────────────────────────
    if not args.eval_only:
        n_ep = 50 if args.quick else args.episodes
        n_st = 300 if args.quick else args.steps

        trained_agents, metrics = train(
            n_episodes=n_ep,
            max_steps=n_st,
            n_intersections=4,
            log_interval=max(10, n_ep // 10),
            verbose=True,
        )

        # Save metrics for plotting
        import json
        metrics_data = {
            'rewards': metrics.episode_rewards,
            'throughputs': metrics.episode_throughputs,
            'waiting_times': metrics.episode_waiting,
            'avg_queues': metrics.episode_avg_queues,
            'losses': metrics.episode_losses,
        }
        os.makedirs('outputs', exist_ok=True)
        with open('outputs/training_metrics.json', 'w') as f:
            json.dump(metrics_data, f)

    else:
        # Load pre-trained agents
        print("Loading saved models...")
        trained_agents = [DQNAgent(state_size=14, action_size=2) for _ in range(4)]
        for i, agent in enumerate(trained_agents):
            path = f'models/best_agent_{i}.pth'
            if os.path.exists(path):
                agent.load(path)
                agent.epsilon = 0.0  # pure exploitation
                print(f"  Loaded agent {i} from {path}")
            else:
                print(f"  No saved model at {path}, using untrained agent")

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\nRunning evaluation across all controllers...")
    results = evaluate_controllers(
        n_eval_episodes=5,
        max_steps=500,
        trained_agents=trained_agents,
    )
    print_comparison_table(results)

    # ── Visualizations ────────────────────────────────────────────────────────
    os.makedirs('outputs/plots', exist_ok=True)
    print("\nGenerating visualizations...")

    if os.path.exists('outputs/training_metrics.json') and not args.eval_only:
        plot_training_curves(
            metrics_path='outputs/training_metrics.json',
            save_path='outputs/plots/training_curves.png'
        )

    plot_comparison(results, save_path='outputs/plots/comparison.png')
    visualize_multi_intersection(trained_agents, n_steps=200,
                                  save_path='outputs/plots/simulation_snapshot.png')
    plot_phase_heatmap(trained_agents, n_steps=500,
                       save_path='outputs/plots/phase_heatmap.png')

    print("\n" + "=" * 70)
    print("  ALL OUTPUTS SAVED TO: outputs/")
    print("  ├── training_metrics.json")
    print("  └── plots/")
    print("       ├── training_curves.png")
    print("       ├── comparison.png")
    print("       ├── simulation_snapshot.png")
    print("       └── phase_heatmap.png")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    main()
