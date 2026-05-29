# ⚛️ QuantumRoute — Quantum-Classical Hybrid Route Optimizer

Solves the Travelling Salesman Problem using QAOA (Quantum Approximate Optimization Algorithm) and benchmarks it against classical brute-force.

## What it does
- Models TSP as a **QUBO** (Quadratic Unconstrained Binary Optimization) problem
- Implements **QAOA** using Qiskit on IBM Quantum Simulator
- Uses **16 qubits** to encode a 4-city routing problem
- Compares quantum vs classical solutions side by side on real Indian city data

## Results
- Classical (brute force): **4,039 km** — exact optimal
- QAOA (quantum): **4,211 km** — 4.3% gap from optimal
- Both find the same core route: Mumbai → Delhi → Bangalore → Chennai

## Key insight
QAOA with p=1 layer achieves ~95.7% of optimal. More layers → better approximation. Quantum advantage expected for n>20 cities where classical O(n!) becomes infeasible.

## Tech stack
`Python` `Qiskit` `Qiskit-Aer` `QAOA` `IBM Quantum Simulator` `Streamlit` `Folium` `SciPy`

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```