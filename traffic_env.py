"""
Traffic Environment for Reinforcement Learning
Simulates a 4-way intersection with realistic traffic dynamics
"""

import numpy as np
import random
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Dict


@dataclass
class Lane:
    """Represents a single traffic lane"""
    direction: str          # N, S, E, W
    vehicles: int = 0       # Current vehicle count
    waiting_time: float = 0.0  # Cumulative waiting time
    arrival_rate: float = 0.1  # Vehicles per timestep (Poisson)
    max_capacity: int = 30

    def add_vehicles(self):
        """Simulate vehicle arrivals using Poisson process"""
        arrivals = np.random.poisson(self.arrival_rate)
        self.vehicles = min(self.vehicles + arrivals, self.max_capacity)

    def clear_vehicles(self, green_duration: int) -> int:
        """Clear vehicles during green phase"""
        # ~2 vehicles pass per second during green
        discharged = min(self.vehicles, int(green_duration * 2))
        self.vehicles -= discharged
        return discharged

    def update_waiting(self, is_red: bool):
        if is_red and self.vehicles > 0:
            self.waiting_time += self.vehicles


class TrafficPhase:
    """Defines a signal phase (which directions get green)"""
    PHASES = {
        0: {'green': ['N', 'S'], 'red': ['E', 'W'], 'name': 'NS Green'},
        1: {'green': ['N_left', 'S_left'], 'red': ['E', 'W', 'N', 'S'], 'name': 'NS Left Turn'},
        2: {'green': ['E', 'W'], 'red': ['N', 'S'], 'name': 'EW Green'},
        3: {'green': ['E_left', 'W_left'], 'red': ['N', 'S', 'E', 'W'], 'name': 'EW Left Turn'},
    }


class TrafficIntersection:
    """
    Simulates a 4-way traffic intersection with:
    - 8 lanes (N,S,E,W straight + left turns)
    - 4 signal phases
    - Realistic vehicle dynamics
    """

    def __init__(self, intersection_id: int = 0, time_of_day: str = 'normal'):
        self.id = intersection_id
        self.time_of_day = time_of_day

        # Traffic lanes
        self.lanes = self._init_lanes(time_of_day)

        # Signal state
        self.current_phase = 0
        self.phase_duration = 0
        self.min_green = 5   # seconds
        self.max_green = 60  # seconds
        self.yellow_time = 3

        # Metrics
        self.total_waiting_time = 0.0
        self.total_throughput = 0
        self.step_count = 0
        self.phase_history = []

    def _init_lanes(self, time_of_day: str) -> Dict[str, Lane]:
        """Initialize lanes with time-dependent traffic rates"""
        base_rates = {
            'morning_peak': {'N': 0.35, 'S': 0.20, 'E': 0.30, 'W': 0.25,
                             'N_left': 0.10, 'S_left': 0.08, 'E_left': 0.12, 'W_left': 0.09},
            'evening_peak': {'N': 0.20, 'S': 0.35, 'E': 0.25, 'W': 0.30,
                             'N_left': 0.08, 'S_left': 0.10, 'E_left': 0.09, 'W_left': 0.12},
            'normal':       {'N': 0.18, 'S': 0.18, 'E': 0.18, 'W': 0.18,
                             'N_left': 0.06, 'S_left': 0.06, 'E_left': 0.06, 'W_left': 0.06},
            'night':        {'N': 0.06, 'S': 0.06, 'E': 0.06, 'W': 0.06,
                             'N_left': 0.02, 'S_left': 0.02, 'E_left': 0.02, 'W_left': 0.02},
        }
        rates = base_rates.get(time_of_day, base_rates['normal'])
        return {name: Lane(direction=name, arrival_rate=rate) for name, rate in rates.items()}

    def get_state(self) -> np.ndarray:
        """
        State vector for RL agent:
        - Vehicle counts per lane (8)
        - Current phase (one-hot, 4)
        - Phase duration normalized (1)
        - Queue pressure (1) — ratio of total vehicles to capacity
        Total: 14 features
        """
        queue_counts = np.array([self.lanes[d].vehicles for d in
                                 ['N', 'S', 'E', 'W', 'N_left', 'S_left', 'E_left', 'W_left']],
                                dtype=np.float32) / 30.0  # normalize by capacity

        phase_onehot = np.zeros(4, dtype=np.float32)
        phase_onehot[self.current_phase] = 1.0

        phase_dur_norm = np.array([self.phase_duration / self.max_green], dtype=np.float32)

        total_vehicles = sum(l.vehicles for l in self.lanes.values())
        total_cap = sum(l.max_capacity for l in self.lanes.values())
        pressure = np.array([total_vehicles / total_cap], dtype=np.float32)

        return np.concatenate([queue_counts, phase_onehot, phase_dur_norm, pressure])

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Execute one timestep.
        action: 0 = keep current phase, 1 = switch to next phase

        Returns: (next_state, reward, done, info)
        """
        self.step_count += 1
        prev_waiting = sum(l.waiting_time for l in self.lanes.values())

        # --- Phase switching ---
        switched = False
        if action == 1 and self.phase_duration >= self.min_green:
            self.current_phase = (self.current_phase + 1) % 4
            self.phase_duration = 0
            switched = True
        else:
            self.phase_duration += 1

        # --- Vehicle arrivals ---
        for lane in self.lanes.values():
            lane.add_vehicles()

        # --- Green phase discharge ---
        green_dirs = TrafficPhase.PHASES[self.current_phase]['green']
        throughput = 0
        for d in green_dirs:
            if d in self.lanes:
                discharged = self.lanes[d].clear_vehicles(1)
                throughput += discharged

        # --- Update waiting times ---
        red_dirs = TrafficPhase.PHASES[self.current_phase]['red']
        for d in red_dirs:
            if d in self.lanes:
                self.lanes[d].update_waiting(is_red=True)

        # --- Metrics ---
        self.total_throughput += throughput
        curr_waiting = sum(l.waiting_time for l in self.lanes.values())
        self.total_waiting_time = curr_waiting

        # --- Reward function ---
        reward = self._compute_reward(throughput, prev_waiting, curr_waiting, switched)

        # --- Done condition (episode length) ---
        done = self.step_count >= 3600  # 1 hour simulation

        info = {
            'phase': TrafficPhase.PHASES[self.current_phase]['name'],
            'throughput': throughput,
            'total_throughput': self.total_throughput,
            'avg_queue': np.mean([l.vehicles for l in self.lanes.values()]),
            'max_queue': max(l.vehicles for l in self.lanes.values()),
            'waiting_time': curr_waiting,
            'switched': switched,
        }

        self.phase_history.append(self.current_phase)
        return self.get_state(), reward, done, info

    def _compute_reward(self, throughput, prev_waiting, curr_waiting, switched) -> float:
        """
        Multi-objective reward:
        + Throughput bonus (vehicles cleared)
        - Waiting time penalty (queue buildup)
        - Starvation penalty (lane with too long wait)
        - Unnecessary switching penalty
        """
        # Throughput reward
        r_throughput = throughput * 2.0

        # Waiting time reduction reward
        r_wait = -(curr_waiting - prev_waiting) * 0.1

        # Starvation penalty — penalize if any single lane waits too long
        max_wait = max(l.waiting_time for l in self.lanes.values())
        r_starvation = -max(0, max_wait - 100) * 0.05

        # Smooth switching penalty
        r_switch = -1.0 if switched and self.phase_duration < self.min_green else 0.0

        # Congestion penalty
        total_vehicles = sum(l.vehicles for l in self.lanes.values())
        r_congestion = -total_vehicles * 0.05

        return r_throughput + r_wait + r_starvation + r_switch + r_congestion

    def reset(self) -> np.ndarray:
        """Reset intersection to initial state"""
        for lane in self.lanes.values():
            lane.vehicles = random.randint(0, 5)
            lane.waiting_time = 0.0
        self.current_phase = 0
        self.phase_duration = 0
        self.total_waiting_time = 0.0
        self.total_throughput = 0
        self.step_count = 0
        self.phase_history = []
        return self.get_state()


class MultiIntersectionEnv:
    """
    Multi-intersection environment with 4 connected intersections
    """
    def __init__(self, n_intersections: int = 4):
        self.n = n_intersections
        time_slots = ['morning_peak', 'normal', 'evening_peak', 'night']
        self.intersections = [
            TrafficIntersection(i, time_slots[i % len(time_slots)])
            for i in range(n_intersections)
        ]
        self.state_size = 14   # per intersection
        self.action_size = 2   # keep / switch

    def reset(self) -> List[np.ndarray]:
        return [inter.reset() for inter in self.intersections]

    def step(self, actions: List[int]):
        results = [inter.step(a) for inter, a in zip(self.intersections, actions)]
        states = [r[0] for r in results]
        rewards = [r[1] for r in results]
        dones = [r[2] for r in results]
        infos = [r[3] for r in results]
        return states, rewards, dones, infos
