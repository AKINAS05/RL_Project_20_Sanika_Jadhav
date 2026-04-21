"""
Visualization Module — Adaptive Traffic Signal Control RL System

Provides:
1. Training curve plots (rewards, loss, queue, throughput)
2. Controller comparison bar charts
3. Live intersection simulation visualization
4. Phase distribution heatmap
"""

import numpy as np
import os
import json
from typing import List

try:
    import matplotlib
    matplotlib.use('Agg')  # headless backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.gridspec as gridspec
    from matplotlib.animation import FuncAnimation
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from traffic_env import MultiIntersectionEnv, TrafficPhase
from dqn_agent import DQNAgent


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING CURVES
# ═══════════════════════════════════════════════════════════════════════════════

def plot_training_curves(metrics_path: str = 'training_metrics.json',
                         save_path: str = 'plots/training_curves.png'):
    """Plot comprehensive training performance curves"""
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib not available. Skipping plots.")
        return

    with open(metrics_path) as f:
        data = json.load(f)

    rewards = np.array(data['rewards'])
    throughputs = np.array(data['throughputs'])
    queues = np.array(data['avg_queues'])
    losses = np.array(data['losses'])

    def moving_avg(x, w=20):
        if len(x) < w:
            return x
        return np.convolve(x, np.ones(w)/w, mode='valid')

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('#0d1117')

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    style = {
        'facecolor': '#161b22',
        'title_color': '#e6edf3',
        'label_color': '#8b949e',
        'raw_color': '#21262d',
        'smooth_color': '#58a6ff',
        'grid_color': '#21262d',
        'accent': '#3fb950',
        'warn': '#f85149',
    }

    configs = [
        (gs[0, 0], rewards, "Episode Reward", "Reward", style['smooth_color']),
        (gs[0, 1], throughputs, "Vehicle Throughput", "Vehicles / Episode", style['accent']),
        (gs[1, 0], queues, "Average Queue Length", "Vehicles in Queue", style['warn']),
        (gs[1, 1], losses, "Training Loss", "Huber Loss", '#d2a8ff'),
    ]

    for spec, data_arr, title, ylabel, color in configs:
        ax = fig.add_subplot(spec)
        ax.set_facecolor(style['facecolor'])
        eps = np.arange(len(data_arr))
        ax.plot(eps, data_arr, color=style['raw_color'], linewidth=0.8, alpha=0.7)
        smoothed = moving_avg(data_arr, 20)
        pad = len(eps) - len(smoothed)
        ax.plot(eps[pad:], smoothed, color=color, linewidth=2.2, label='20-ep avg')
        ax.set_title(title, color=style['title_color'], fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel("Episode", color=style['label_color'], fontsize=9)
        ax.set_ylabel(ylabel, color=style['label_color'], fontsize=9)
        ax.tick_params(colors=style['label_color'])
        for spine in ax.spines.values():
            spine.set_edgecolor(style['grid_color'])
        ax.grid(True, color=style['grid_color'], linewidth=0.5, alpha=0.8)
        ax.legend(fontsize=8, facecolor='#21262d', labelcolor=style['title_color'],
                  edgecolor=style['grid_color'])

    fig.suptitle("Adaptive Traffic Signal Control — Training Progress",
                 color='#e6edf3', fontsize=15, fontweight='bold', y=0.98)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Training curves saved to {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# COMPARISON BAR CHART
# ═══════════════════════════════════════════════════════════════════════════════

def plot_comparison(results: dict, save_path: str = 'plots/comparison.png'):
    """Plot grouped bar chart comparing all controllers"""
    if not MATPLOTLIB_AVAILABLE:
        return

    controllers = list(results.keys())
    metrics_keys = ['throughput', 'avg_queue', 'waiting_time']
    metric_labels = ['Throughput\n(vehicles/ep)', 'Avg Queue\n(vehicles)', 'Wait Time\n(cumulative)']

    # Normalize each metric to [0, 1] for fair comparison
    normalized = {}
    for mk in metrics_keys:
        vals = np.array([results[c][mk] for c in controllers], dtype=float)
        vmin, vmax = vals.min(), vals.max()
        normalized[mk] = (vals - vmin) / (vmax - vmin + 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.patch.set_facecolor('#0d1117')

    palette = ['#58a6ff', '#3fb950', '#f85149', '#d2a8ff', '#ffa657']
    colors = [palette[i % len(palette)] for i in range(len(controllers))]

    for ax, mk, ml in zip(axes, metrics_keys, metric_labels):
        ax.set_facecolor('#161b22')
        raw_vals = [results[c][mk] for c in controllers]
        bars = ax.bar(range(len(controllers)), raw_vals, color=colors,
                      edgecolor='#21262d', linewidth=0.8, width=0.65)

        # Value labels on bars
        for bar, val in zip(bars, raw_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * max(raw_vals),
                    f'{val:.0f}', ha='center', va='bottom', color='#e6edf3', fontsize=8)

        ax.set_xticks(range(len(controllers)))
        ax.set_xticklabels([c.replace(' ', '\n') for c in controllers],
                           color='#8b949e', fontsize=8)
        ax.set_title(ml, color='#e6edf3', fontsize=11, fontweight='bold')
        ax.tick_params(axis='y', colors='#8b949e')
        for spine in ax.spines.values():
            spine.set_edgecolor('#21262d')
        ax.grid(axis='y', color='#21262d', linewidth=0.5)
        ax.set_facecolor('#161b22')

    fig.suptitle("Controller Comparison — Adaptive Traffic Signal Control",
                 color='#e6edf3', fontsize=13, fontweight='bold', y=1.02)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Comparison chart saved to {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# INTERSECTION SNAPSHOT VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def draw_intersection_snapshot(intersection, ax, title="Intersection"):
    """Draw current intersection state: lanes, queues, signal phase"""
    ax.set_facecolor('#0d1117')
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Road background
    road_w = 1.2
    ax.add_patch(plt.Rectangle((-road_w, -5), road_w*2, 10, color='#21262d', zorder=1))
    ax.add_patch(plt.Rectangle((-5, -road_w), 10, road_w*2, color='#21262d', zorder=1))
    ax.add_patch(plt.Rectangle((-road_w, -road_w), road_w*2, road_w*2, color='#30363d', zorder=2))

    phase_info = TrafficPhase.PHASES[intersection.current_phase]
    green_dirs = phase_info['green']

    # Direction configs: (lane_key, x_bar, y_bar, bar_w, bar_h, label_x, label_y, rotation)
    lane_configs = {
        'N':      {'bar': (-0.6, 1.5, 0.5, None, 3.0), 'label': (-1.5, 3.0), 'dir': 'N'},
        'S':      {'bar': (0.1, 1.5, 0.5, None, -4.5), 'label': (1.5, -4.0), 'dir': 'S'},
        'E':      {'bar': (1.5, 0.1, None, 3.0, 0.5), 'label': (4.0, 1.2), 'dir': 'E'},
        'W':      {'bar': (-4.5, -0.6, None, 3.0, 0.5), 'label': (-4.0, -1.2), 'dir': 'W'},
    }

    for lane_key, cfg in lane_configs.items():
        if lane_key not in intersection.lanes:
            continue
        lane = intersection.lanes[lane_key]
        is_green = lane_key in green_dirs or lane_key.replace('_left', '') in green_dirs

        color = '#3fb950' if is_green else '#f85149'
        fill_ratio = lane.vehicles / lane.max_capacity

        # Draw queue bar
        bx, by = cfg['bar'][0], cfg['bar'][1]
        is_vertical = lane_key in ('N', 'S')
        if is_vertical:
            bar_h = 3.0 * fill_ratio
            bar_w = 0.45
            if lane_key == 'N':
                ax.add_patch(plt.Rectangle((bx, by), bar_w, bar_h, color=color, alpha=0.8, zorder=3))
            else:
                ax.add_patch(plt.Rectangle((bx, by - bar_h + 3.0*(1-fill_ratio)), bar_w, bar_h,
                                            color=color, alpha=0.8, zorder=3))
        else:
            bar_w = 3.0 * fill_ratio
            bar_h = 0.45
            if lane_key == 'E':
                ax.add_patch(plt.Rectangle((bx, by), bar_w, bar_h, color=color, alpha=0.8, zorder=3))
            else:
                ax.add_patch(plt.Rectangle((bx - bar_w + 3.0*(1-fill_ratio), by), bar_w, bar_h,
                                            color=color, alpha=0.8, zorder=3))

        # Labels
        lx, ly = cfg['label']
        ax.text(lx, ly, f'{lane_key}: {lane.vehicles}',
                color='#e6edf3', fontsize=7.5, ha='center', va='center',
                fontweight='bold', zorder=5)

    # Phase indicator
    ax.text(0, 0, phase_info['name'].replace(' ', '\n'),
            color='#e6edf3', fontsize=7, ha='center', va='center',
            fontweight='bold', zorder=6,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#30363d', edgecolor='#58a6ff', linewidth=1))

    ax.set_title(title, color='#e6edf3', fontsize=9, fontweight='bold')


def visualize_multi_intersection(agents: List, n_steps: int = 200,
                                  save_path: str = 'plots/simulation.png'):
    """Run a simulation and save a snapshot grid of all intersections"""
    if not MATPLOTLIB_AVAILABLE:
        return

    env = MultiIntersectionEnv(4)
    states = env.reset()

    # Warm up the simulation
    for _ in range(n_steps):
        actions = [agents[i].select_action(states[i], training=False) for i in range(4)]
        states, _, dones, _ = env.step(actions)
        if all(dones):
            break

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.patch.set_facecolor('#0d1117')

    time_labels = ['Morning Peak', 'Normal', 'Evening Peak', 'Night']
    for i, ax in enumerate(axes.flat):
        draw_intersection_snapshot(env.intersections[i], ax,
                                   title=f"Intersection {i+1} ({time_labels[i]})")

    fig.suptitle("Multi-Intersection Simulation Snapshot — Adaptive RL Control",
                 color='#e6edf3', fontsize=13, fontweight='bold')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Simulation snapshot saved to {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE DISTRIBUTION HEATMAP
# ═══════════════════════════════════════════════════════════════════════════════

def plot_phase_heatmap(agents: List, n_steps: int = 500,
                       save_path: str = 'plots/phase_heatmap.png'):
    """Visualize how often each phase is active per intersection"""
    if not MATPLOTLIB_AVAILABLE:
        return

    env = MultiIntersectionEnv(4)
    states = env.reset()
    phase_counts = np.zeros((4, 4))  # [intersection, phase]

    for _ in range(n_steps):
        actions = [agents[i].select_action(states[i], training=False) for i in range(4)]
        states, _, dones, _ = env.step(actions)
        for i, inter in enumerate(env.intersections):
            phase_counts[i, inter.current_phase] += 1
        if all(dones):
            break

    # Normalize to percentages
    phase_pct = phase_counts / phase_counts.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    im = ax.imshow(phase_pct, cmap='Blues', aspect='auto', vmin=0, vmax=50)

    phase_names = ['NS Green', 'NS Left Turn', 'EW Green', 'EW Left Turn']
    inter_labels = ['Intersection 1\n(Morning Peak)', 'Intersection 2\n(Normal)',
                    'Intersection 3\n(Evening Peak)', 'Intersection 4\n(Night)']

    ax.set_xticks(range(4))
    ax.set_xticklabels(phase_names, color='#8b949e', fontsize=9)
    ax.set_yticks(range(4))
    ax.set_yticklabels(inter_labels, color='#8b949e', fontsize=9)

    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{phase_pct[i, j]:.1f}%',
                    ha='center', va='center', color='#e6edf3', fontsize=10, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors='#8b949e')
    cbar.set_label('% Time Active', color='#8b949e')

    ax.set_title('Phase Distribution Heatmap — Adaptive RL Controller',
                 color='#e6edf3', fontsize=12, fontweight='bold', pad=10)
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#21262d')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Phase heatmap saved to {save_path}")


