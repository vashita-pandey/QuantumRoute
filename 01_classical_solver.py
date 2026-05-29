import numpy as np
import itertools
import time
import json
import os

os.makedirs("data", exist_ok=True)

# ── City definitions (delivery route problem) ─────────────────
CITIES = {
    "Mumbai":    (19.0760, 72.8777),
    "Delhi":     (28.6139, 77.2090),
    "Bangalore": (12.9716, 77.5946),
    "Chennai":   (13.0827, 80.2707),
    "Kolkata":   (22.5726, 88.3639),
    "Hyderabad": (17.3850, 78.4867),
}

def haversine(c1, c2):
    """Distance in km between two lat/lon points."""
    lat1, lon1 = np.radians(c1)
    lat2, lon2 = np.radians(c2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def build_distance_matrix(cities):
    names = list(cities.keys())
    n     = len(names)
    dist  = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i][j] = haversine(cities[names[i]], cities[names[j]])
    return dist, names

def route_distance(route, dist_matrix):
    total = sum(dist_matrix[route[i]][route[i+1]]
                for i in range(len(route)-1))
    total += dist_matrix[route[-1]][route[0]]  # return to start
    return total

def brute_force_tsp(dist_matrix, n_cities=None):
    """Solve TSP by trying all permutations."""
    n = len(dist_matrix) if n_cities is None else n_cities
    cities = list(range(n))
    best_route    = None
    best_distance = float("inf")

    start = time.time()
    for perm in itertools.permutations(cities[1:]):  # fix city 0 as start
        route = [0] + list(perm)
        dist  = route_distance(route, dist_matrix)
        if dist < best_distance:
            best_distance = dist
            best_route    = route
    elapsed = time.time() - start

    return best_route, best_distance, elapsed

# ── Nearest neighbor heuristic (for larger problems) ──────────
def nearest_neighbor_tsp(dist_matrix, start=0):
    n        = len(dist_matrix)
    visited  = [False] * n
    route    = [start]
    visited[start] = True

    for _ in range(n - 1):
        current = route[-1]
        nearest = min(
            (j for j in range(n) if not visited[j]),
            key=lambda j: dist_matrix[current][j]
        )
        route.append(nearest)
        visited[nearest] = True

    return route, route_distance(route, dist_matrix)

if __name__ == "__main__":
    print("Building distance matrix for Indian cities...")
    dist_matrix, city_names = build_distance_matrix(CITIES)

    print("\nDistance matrix (km):")
    print(f"{'':12}", end="")
    for name in city_names:
        print(f"{name[:8]:10}", end="")
    print()
    for i, name in enumerate(city_names):
        print(f"{name[:12]:12}", end="")
        for j in range(len(city_names)):
            print(f"{dist_matrix[i][j]:10.0f}", end="")
        print()

    # Solve with 4 cities (brute force)
    n_cities = 4
    print(f"\nSolving TSP for first {n_cities} cities...")
    route, distance, elapsed = brute_force_tsp(dist_matrix, n_cities)
    route_names = [city_names[i] for i in route]

    print(f"\n── Classical Solution ──")
    print(f"Route    : {' → '.join(route_names)} → {route_names[0]}")
    print(f"Distance : {distance:.1f} km")
    print(f"Time     : {elapsed:.4f} seconds")
    import math
    print(f"Factorial: {n_cities}! = {math.factorial(n_cities)} permutations checked")

    # Also run nearest neighbor on all 6 cities
    nn_route, nn_dist = nearest_neighbor_tsp(dist_matrix)
    nn_names = [city_names[i] for i in nn_route]
    print(f"\n── Nearest Neighbor (all 6 cities) ──")
    print(f"Route    : {' → '.join(nn_names)} → {nn_names[0]}")
    print(f"Distance : {nn_dist:.1f} km")

    # Save for dashboard
    result = {
        "cities":       city_names,
        "coords":       list(CITIES.values()),
        "dist_matrix":  dist_matrix.tolist(),
        "classical": {
            "route":     route,
            "route_names": route_names,
            "distance":  distance,
            "time":      elapsed,
            "n_cities":  n_cities
        },
        "nn_heuristic": {
            "route":     nn_route,
            "route_names": nn_names,
            "distance":  nn_dist
        }
    }
    with open("data/classical_result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n✓ Saved to data/classical_result.json")