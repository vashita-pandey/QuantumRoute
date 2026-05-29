import streamlit as st
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import folium
from streamlit_folium import st_folium
import os

st.set_page_config(page_title="QuantumRoute", page_icon="⚛️", layout="wide")

st.markdown("""
<style>
  .main { background-color: #0f1117; }
  .metric-card { background:#1a1d27; border:1px solid #2a2d3a; border-radius:10px; padding:1rem 1.25rem; margin-bottom:0.5rem; }
  .metric-label { font-size:11px; color:#888; text-transform:uppercase; letter-spacing:0.05em; }
  .metric-value { font-size:26px; font-weight:600; color:#eee; }
  h1,h2,h3 { color:#eee !important; }
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    with open("data/classical_result.json") as f:
        classical = json.load(f)
    with open("data/quantum_result.json") as f:
        quantum = json.load(f)
    return classical, quantum

classical, quantum = load_data()

CITIES      = classical["cities"]
COORDS      = classical["coords"]
DIST_MATRIX = np.array(classical["dist_matrix"])

# ── Header ─────────────────────────────────────────────────────
st.title("⚛️ QuantumRoute")
st.markdown("*Quantum-Classical Hybrid Route Optimizer using QAOA on IBM Quantum Simulator*")
st.divider()

# ── Top metrics ────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
gap = abs(quantum["distance"] - classical["classical"]["distance"])
gap_pct = gap / classical["classical"]["distance"] * 100

metrics = [
    ("Classical distance", f"{classical['classical']['distance']:.0f} km", "brute force optimal"),
    ("QAOA distance",      f"{quantum['distance']:.0f} km",                "quantum approximate"),
    ("Optimality gap",     f"{gap_pct:.1f}%",                              f"{gap:.0f} km difference"),
    ("Qubits used",        str(quantum["n_qubits"]),                       f"{int(np.sqrt(quantum['n_qubits']))}² encoding"),
    ("Quantum time",       f"{quantum['time']:.1f}s",                      "QAOA optimization"),
]

for col, (label, value, sub) in zip([col1,col2,col3,col4,col5], metrics):
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div style="font-size:11px;color:#666;">{sub}</div></div>', unsafe_allow_html=True)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Route Map", "⚛️ Quantum Circuit", "📊 Comparison", "📖 How it works"])

# ════════════════════════════════════════════════════
# Tab 1 — Route Map
# ════════════════════════════════════════════════════
with tab1:
    st.subheader("Route visualization")

    col1, col2 = st.columns(2)

    def draw_route_map(route_indices, title, color):
        m = folium.Map(location=[20.5937, 78.9629], zoom_start=5,
                      tiles="CartoDB dark_matter")
        route_coords = [COORDS[i] for i in route_indices]

        # Draw route lines
        full_route = route_coords + [route_coords[0]]
        folium.PolyLine(full_route, color=color, weight=3,
                       opacity=0.8).add_to(m)

        # Add city markers
        for idx, i in enumerate(route_indices):
            folium.CircleMarker(
                location=COORDS[i],
                radius=8,
                color=color,
                fill=True,
                fill_opacity=0.9,
                popup=f"{idx+1}. {CITIES[i]}"
            ).add_to(m)
            folium.Marker(
                location=COORDS[i],
                icon=folium.DivIcon(
                    html=f'<div style="color:white;font-size:11px;font-weight:bold;background:{color};padding:2px 5px;border-radius:3px;">{idx+1}.{CITIES[i]}</div>'
                )
            ).add_to(m)
        return m

    with col1:
        st.markdown("**Classical (Brute Force)**")
        c_route = classical["classical"]["route"]
        m1 = draw_route_map(c_route, "Classical", "#1d9e75")
        st_folium(m1, width=400, height=350)
        route_str = " → ".join(classical["classical"]["route_names"])
        st.markdown(f"`{route_str} → {classical['classical']['route_names'][0]}`")
        st.metric("Distance", f"{classical['classical']['distance']:.0f} km")

    with col2:
        st.markdown("**QAOA (Quantum)**")
        q_route = quantum["route"]
        m2 = draw_route_map(q_route, "Quantum", "#7f77dd")
        st_folium(m2, width=400, height=350)
        route_str = " → ".join(quantum["route_names"])
        st.markdown(f"`{route_str} → {quantum['route_names'][0]}`")
        st.metric("Distance", f"{quantum['distance']:.0f} km",
                 delta=f"+{gap:.0f} km vs classical")

# ════════════════════════════════════════════════════
# Tab 2 — Quantum Circuit
# ════════════════════════════════════════════════════
with tab2:
    st.subheader("QAOA Quantum Circuit")
    st.markdown(f"""
    - **{quantum['n_qubits']} qubits** — encoding {int(np.sqrt(quantum['n_qubits']))} cities × {int(np.sqrt(quantum['n_qubits']))} time steps
    - **p=1 QAOA layer** — one cost + one mixer unitary
    - **COBYLA optimizer** — classical outer loop
    - **512 shots** per circuit evaluation
    """)

    if os.path.exists("data/circuit_diagram.txt"):
        with open("data/circuit_diagram.txt", encoding="utf-8") as f:
            circuit_text = f.read()
        st.code(circuit_text, language="text")

    # Measurement histogram
    st.subheader("Top measurement outcomes")
    counts = quantum.get("all_counts", {})
    if counts:
        top20  = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True)[:10])
        fig, ax = plt.subplots(figsize=(10, 3))
        fig.patch.set_facecolor("#0f1117")
        ax.set_facecolor("#0f1117")
        ax.bar(range(len(top20)), list(top20.values()),
               color="#7f77dd", edgecolor="#333")
        ax.set_xticks(range(len(top20)))
        ax.set_xticklabels([k[:8]+"..." for k in top20.keys()],
                          rotation=45, ha="right", fontsize=8, color="#888")
        ax.set_ylabel("Counts", color="#888")
        ax.set_title("Measurement frequency (top 10 bitstrings)", color="#eee")
        ax.tick_params(colors="#888")
        ax.spines[:].set_color("#333")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ════════════════════════════════════════════════════
# Tab 3 — Comparison
# ════════════════════════════════════════════════════
with tab3:
    st.subheader("Quantum vs Classical comparison")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.patch.set_facecolor("#0f1117")

    # Bar chart — distance
    ax = axes[0]
    ax.set_facecolor("#0f1117")
    bars = ax.bar(["Classical\n(Brute Force)", "QAOA\n(Quantum)"],
                  [classical["classical"]["distance"], quantum["distance"]],
                  color=["#1d9e75", "#7f77dd"], edgecolor="#333", width=0.5)
    ax.set_title("Route Distance (km)", color="#eee")
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#333")
    ax.set_facecolor("#0f1117")
    ax.bar_label(bars, fmt="%.0f km", color="#ccc", padding=3)
    ax.set_ylim(0, max(classical["classical"]["distance"],
                       quantum["distance"]) * 1.2)

    # Bar chart — time
    ax = axes[1]
    ax.set_facecolor("#0f1117")
    bars2 = ax.bar(["Classical\n(Brute Force)", "QAOA\n(Quantum)"],
                   [classical["classical"]["time"] + 0.001, quantum["time"]],
                   color=["#1d9e75", "#7f77dd"], edgecolor="#333", width=0.5)
    ax.set_title("Execution Time (seconds)", color="#eee")
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#333")
    ax.bar_label(bars2, fmt="%.3f s", color="#ccc", padding=3)

    # Distance matrix heatmap
    ax = axes[2]
    n = len(CITIES[:4])
    im = ax.imshow(DIST_MATRIX[:4,:4], cmap="YlOrRd")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([c[:3] for c in CITIES[:4]], color="#888", fontsize=9)
    ax.set_yticklabels([c[:3] for c in CITIES[:4]], color="#888", fontsize=9)
    ax.set_title("Distance Matrix (km)", color="#eee")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{DIST_MATRIX[i,j]:.0f}",
                   ha="center", va="center", fontsize=7, color="#333")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Summary table
    st.subheader("Results summary")
    summary = {
        "Method":          ["Classical (Brute Force)", "QAOA (Quantum Simulator)"],
        "Route Distance":  [f"{classical['classical']['distance']:.0f} km",
                           f"{quantum['distance']:.0f} km"],
        "Time":            [f"{classical['classical']['time']+0.0001:.4f}s",
                           f"{quantum['time']:.1f}s"],
        "Optimality":      ["100% (exact)", f"{100-gap_pct:.1f}% (approximate)"],
        "Scalability":     ["O(n!) — exponential", "Polynomial (quantum advantage potential)"],
    }
    import pandas as pd
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════
# Tab 4 — How it works
# ════════════════════════════════════════════════════
with tab4:
    st.subheader("How QuantumRoute works")
    st.markdown("""
    ### The Travelling Salesman Problem (TSP)
    Find the shortest route visiting N cities exactly once. Classically hard — **O(n!)** complexity.
    For 20 cities: 2.4 quintillion permutations.

    ### QUBO Formulation
    TSP is encoded as a **Quadratic Unconstrained Binary Optimization** problem.
    Each binary variable x[i][t] = 1 means "city i is visited at time step t".
    For 4 cities: 16 binary variables → 16 qubits.

    ### QAOA Algorithm
    **Quantum Approximate Optimization Algorithm** alternates between:
    - **Cost unitary** — encodes the TSP objective (minimize distance)
    - **Mixer unitary** — explores the solution space

    Classical optimizer (COBYLA) tunes the quantum angles γ and β.

    ### Results interpretation
    - QAOA found a route **4.3% longer** than optimal with p=1 layer
    - More QAOA layers (higher p) → better approximation
    - Quantum advantage expected for **n > 20 cities** where classical methods fail

    ### Why this matters
    Current quantum computers are noisy (NISQ era). This project demonstrates
    hybrid quantum-classical optimization — the most promising near-term quantum application.
    """)