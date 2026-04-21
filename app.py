import streamlit as st
import time
import numpy as np
import matplotlib.pyplot as plt

from traffic_env import TrafficIntersection
from dqn_agent import DQNAgent

st.set_page_config(page_title="RL Traffic Visualizer", layout="wide")

st.title("🚦 Adaptive Traffic Signal Control — RL Visualizer")

# =========================
# INIT
# =========================
if "env" not in st.session_state:
    st.session_state.env = TrafficIntersection(0, "normal")
    st.session_state.agent = DQNAgent()
    st.session_state.state = st.session_state.env.reset()
    st.session_state.running = False

env = st.session_state.env
agent = st.session_state.agent

# =========================
# CONTROLS
# =========================
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("▶ Start"):
        st.session_state.running = True

with col2:
    if st.button("⏸ Stop"):
        st.session_state.running = False

with col3:
    if st.button("🔄 Reset"):
        st.session_state.env = TrafficIntersection(0, "normal")
        st.session_state.state = st.session_state.env.reset()
        st.session_state.running = False

# Speed control
speed = st.slider("Simulation Speed (seconds per step)", 0.2, 2.0, 1.0)

# =========================
# METRICS
# =========================
m1, m2, m3, m4 = st.columns(4)

# =========================
# VISUAL FUNCTION
# =========================
def draw_intersection(queues, phase):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.axis('off')

    # Roads
    ax.add_patch(plt.Rectangle((-1, -5), 2, 10, color='gray'))
    ax.add_patch(plt.Rectangle((-5, -1), 10, 2, color='gray'))

    # Vehicles (simple bars)
    ax.text(0, 4, f"N: {queues['N']}", ha='center', fontsize=12)
    ax.text(0, -4, f"S: {queues['S']}", ha='center', fontsize=12)
    ax.text(4, 0, f"E: {queues['E']}", va='center', fontsize=12)
    ax.text(-4, 0, f"W: {queues['W']}", va='center', fontsize=12)

    # Signal state
    ax.text(0, 0, phase, ha='center', va='center', fontsize=10,
            bbox=dict(facecolor='white', edgecolor='black'))

    return fig

# =========================
# MAIN LOOP
# =========================
placeholder = st.empty()

if st.session_state.running:

    for step in range(100):

        state = st.session_state.state

        # RL decision
        action = agent.select_action(state, training=False)

        next_state, reward, done, info = env.step(action)
        st.session_state.state = next_state

        queues = {
            d: env.lanes[d].vehicles
            for d in ['N', 'S', 'E', 'W']
        }

        total_queue = sum(queues.values())

        # =========================
        # METRICS UPDATE
        # =========================
        m1.metric("🚗 Total Waiting", f"{env.total_waiting_time:.0f}")
        m2.metric("🚀 Throughput", f"{env.total_throughput}")
        m3.metric("🚦 Queue Length", f"{total_queue}")
        m4.metric("🎯 Reward", f"{reward:.2f}")

        # =========================
        # VISUAL DISPLAY
        # =========================
        with placeholder.container():

            col_left, col_right = st.columns([2, 1])

            with col_left:
                st.subheader("🖼️ Traffic Intersection")

                fig = draw_intersection(queues, info['phase'])
                st.pyplot(fig)

            with col_right:
                st.subheader("🧠 RL Decision Explained")

                st.markdown("### 🔍 Current State")
                st.write(f"Queue North: {queues['N']}")
                st.write(f"Queue South: {queues['S']}")
                st.write(f"Queue East: {queues['E']}")
                st.write(f"Queue West: {queues['W']}")

                st.markdown("### ⚙️ Agent Action")
                st.write(f"Action Taken: {'Switch Signal' if action==1 else 'Keep Current Signal'}")

                st.markdown("### 🚦 Signal Phase")
                st.write(f"{info['phase']}")

                st.markdown("### 🎯 Reward Logic")
                st.write("Reward = Throughput - Waiting - Congestion")

        time.sleep(speed)

        if not st.session_state.running:
            break

# =========================
# IDLE
# =========================
if not st.session_state.running:
    st.info("👉 Click 'Start' to see how RL controls traffic step-by-step")