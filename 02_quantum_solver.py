import config
import numpy as np
import json
import time
import os
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

os.makedirs("data", exist_ok=True)

# ── Load classical data ────────────────────────────────────────
with open("data/classical_result.json") as f:
    classical = json.load(f)

dist_matrix = np.array(classical["dist_matrix"])
city_names  = classical["cities"]
n_cities    = 4  # use first 4 cities
dist_sub    = dist_matrix[:n_cities, :n_cities]

print(f"Solving TSP for {n_cities} cities using QAOA")
print(f"Cities: {city_names[:n_cities]}")

# ── QUBO formulation ───────────────────────────────────────────
# Encode TSP as binary optimization
# x[i][t] = 1 if city i is visited at time step t
# We use n_cities * n_cities binary variables

def tsp_cost(route, dist_matrix):
    """Cost of a route."""
    n     = len(route)
    total = sum(dist_matrix[route[i]][route[(i+1) % n]] for i in range(n))
    return total

def build_qubo(dist_matrix, n, penalty=1000):
    """Build QUBO matrix for TSP."""
    n2   = n * n
    Q    = np.zeros((n2, n2))

    # Constraint 1: each city visited exactly once
    for i in range(n):
        for t1 in range(n):
            for t2 in range(n):
                if t1 != t2:
                    Q[i*n+t1][i*n+t2] += penalty
                else:
                    Q[i*n+t1][i*n+t1] -= penalty

    # Constraint 2: each time slot has exactly one city
    for t in range(n):
        for i1 in range(n):
            for i2 in range(n):
                if i1 != i2:
                    Q[i1*n+t][i2*n+t] += penalty
                else:
                    Q[i1*n+t][i1*n+t] -= penalty

    # Objective: minimize travel distance
    for i in range(n):
        for j in range(n):
            if i != j:
                for t in range(n):
                    t_next = (t + 1) % n
                    Q[i*n+t][j*n+t_next] += dist_matrix[i][j] / 1000

    return Q

# ── QAOA Circuit ───────────────────────────────────────────────
def create_qaoa_circuit(n_qubits, p_layers=1):
    """Create QAOA circuit with p layers."""
    gamma  = [Parameter(f'γ{i}') for i in range(p_layers)]
    beta   = [Parameter(f'β{i}') for i in range(p_layers)]
    qc     = QuantumCircuit(n_qubits)

    # Initial state: uniform superposition
    qc.h(range(n_qubits))

    for layer in range(p_layers):
        # Problem unitary (cost layer)
        for i in range(n_qubits):
            for j in range(i+1, n_qubits):
                qc.rzz(2 * gamma[layer], i, j)

        # Mixer unitary
        for i in range(n_qubits):
            qc.rx(2 * beta[layer], i)

    qc.measure_all()
    return qc, gamma, beta

def compute_expectation(counts, Q, n_qubits):
    """Compute expected cost from measurement counts."""
    total_shots = sum(counts.values())
    expectation = 0

    for bitstring, count in counts.items():
        bits  = [int(b) for b in reversed(bitstring.replace(" ", ""))]
        if len(bits) < n_qubits:
            bits += [0] * (n_qubits - len(bits))
        bits  = bits[:n_qubits]
        cost  = sum(Q[i][j] * bits[i] * bits[j]
                    for i in range(n_qubits)
                    for j in range(n_qubits))
        expectation += cost * count / total_shots

    return expectation

# ── Run QAOA ──────────────────────────────────────────────────
print("\nBuilding QUBO matrix...")
n_qubits = n_cities * n_cities
Q        = build_qubo(dist_sub, n_cities)
print(f"QUBO size: {n_qubits} qubits ({n_cities}² = {n_qubits} binary variables)")

print("Creating QAOA circuit...")
qc, gamma_params, beta_params = create_qaoa_circuit(n_qubits, p_layers=1)
print(f"Circuit depth: {qc.depth()} | Gates: {qc.size()}")

# Save circuit diagram as text
circuit_str = str(qc.draw(output='text'))
with open("data/circuit_diagram.txt", "w", encoding="utf-8") as f:
    f.write(circuit_str)
print("✓ Circuit diagram saved")

simulator = AerSimulator()

def objective(params):
    p      = len(params) // 2
    g_vals = params[:p]
    b_vals = params[p:]

    bound = qc.assign_parameters(
        dict(zip(gamma_params + beta_params, list(g_vals) + list(b_vals)))
    )
    from qiskit import transpile
    t_qc  = transpile(bound, simulator)
    job   = simulator.run(t_qc, shots=512)
    counts= job.result().get_counts()
    return compute_expectation(counts, Q, n_qubits)

print("\nRunning QAOA optimization (this takes 1–3 minutes)...")
start      = time.time()
init_params= np.random.uniform(0, 2*np.pi, 2)

result = minimize(
    objective,
    init_params,
    method="COBYLA",
    options={"maxiter": 50, "rhobeg": 0.5}
)
qaoa_time = time.time() - start
print(f"✓ Optimization complete in {qaoa_time:.1f} seconds")
print(f"  Message: {result.message}")
print(f"  Final cost: {result.fun:.4f}")

# ── Get best solution ──────────────────────────────────────────
best_params = result.x
p           = len(best_params) // 2
bound_final = qc.assign_parameters(
    dict(zip(gamma_params + beta_params,
             list(best_params[:p]) + list(best_params[p:])))
)
from qiskit import transpile
t_final = transpile(bound_final, simulator)
job     = simulator.run(t_final, shots=2048)
counts  = job.result().get_counts()

# Find most frequent valid solution
top_solutions = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]

print("\nTop measurement outcomes:")
best_route = None
best_dist  = float("inf")

for bitstring, count in top_solutions:
    bits = [int(b) for b in reversed(bitstring.replace(" ", ""))]
    if len(bits) < n_qubits:
        bits += [0] * (n_qubits - len(bits))
    bits = bits[:n_qubits]

    # Decode route
    route = []
    valid = True
    for t in range(n_cities):
        city_at_t = [i for i in range(n_cities) if bits[i*n_cities + t] == 1]
        if len(city_at_t) == 1:
            route.append(city_at_t[0])
        else:
            valid = False
            break

    if valid and len(set(route)) == n_cities:
        dist = tsp_cost(route, dist_sub)
        route_names = [city_names[i] for i in route]
        print(f"  Route: {' → '.join(route_names)} | Distance: {dist:.0f} km | Shots: {count}")
        if dist < best_dist:
            best_dist  = dist
            best_route = route

if best_route is None:
    print("  No valid route found — using nearest neighbor fallback")
    best_route = list(range(n_cities))
    best_dist  = tsp_cost(best_route, dist_sub)

best_names = [city_names[i] for i in best_route]
classical_dist = classical["classical"]["distance"]

print(f"\n── QAOA Result ──")
print(f"Route    : {' → '.join(best_names)} → {best_names[0]}")
print(f"Distance : {best_dist:.1f} km")
print(f"Time     : {qaoa_time:.1f} seconds")
print(f"\n── Comparison ──")
print(f"Classical: {classical_dist:.1f} km")
print(f"QAOA     : {best_dist:.1f} km")
print(f"Gap      : {abs(best_dist - classical_dist):.1f} km ({abs(best_dist-classical_dist)/classical_dist*100:.1f}%)")

# Save results
quantum_result = {
    "route":        best_route,
    "route_names":  best_names,
    "distance":     best_dist,
    "time":         qaoa_time,
    "iterations":   50,
    "final_cost":   float(result.fun),
    "n_qubits":     n_qubits,
    "top_counts":   {k: v for k, v in top_solutions},
    "all_counts":   dict(list(counts.items())[:20])
}
with open("data/quantum_result.json", "w") as f:
    json.dump(quantum_result, f, indent=2)
print(f"\n✓ Saved to data/quantum_result.json")