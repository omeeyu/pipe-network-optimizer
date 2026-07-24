# Aqualibrium Water Network Genetic Algorithm & Local Search Optimiser

An automated, high-performance Python application designed to solve the **CIVIL 202 Fluid Mechanics Pipe Network Optimisation Challenge** (modeled after the International Aqualibrium Water Competition) using Genetic Algorithms (GA), Graph Theory, and EPANET hydraulic modeling.

---

## 🌊 Engineering Context & Problem Statement

In civil water infrastructure, distributing water equally across multiple urban reservoirs without wasting capital on over-engineered pipes is a classic non-linear optimization problem.

The objective of the **CIVIL 202 Aqualibrium Challenge** is to configure a 24-pipe grid network (`p1` to `p24`) fed by a primary source to distribute water **100% equally** between three target tanks placed at nodes `n5` (Tank 1), `n8` (Tank 2), and `n15` (Tank 3).

### 📐 Physical Design Variables & Constraints
* **Pipe Network Grid:** 24 decision pipes (`p1` to `p24`), each $0.310\text{ m}$ long with a Darcy-Weisbach absolute roughness of $0.006\text{ mm}$.
* **Discrete Diameter Choices:**
  * **Large Pipe:** $7.1\text{ mm}$ internal diameter
  * **Small Pipe:** $3.7\text{ mm}$ internal diameter
  * **Closed Pipe:** $0.001\text{ mm}$ internal diameter (simulates closed valve)
* **Combinatorial Complexity:** $3^{24} \approx 2.82 \times 10^{11}$ (over **282 billion**) potential pipe configurations.
* **Topological Constraints:**
  1. **Maximum Closed Pipes:** No more than 6 grid pipes may be closed ($0.001\text{ mm}$).
  2. **No Dead-Ends:** Every network junction must maintain a node degree $\ge 2$ connected to open pipes.
  3. **Reachability:** All three tanks must maintain an open flow path from the main source.

---

## 🎯 Mathematical Objective Function

The quality of the network design is evaluated using a non-linear penalty score $P$:

1. Flow rates into Tank 1, Tank 2, and Tank 3 ($Q_1, Q_2, Q_3$ in $\text{L/s}$) are extracted from EPANET and ranked from smallest to largest: $Q_A \le Q_B \le Q_C$.
2. The penalty score $P$ is calculated via:
   $$P = 2 Q_C - Q_B - Q_A$$
3. **Goal:** Minimize $P \to 0$ (perfect flow balance across all three tanks).

*Benchmark Target:* A score of $P < 0.0001$ places the design in the **1st Quartile (Top 25%)** of engineering solutions.

---

## ⚡ Algorithmic Architecture

To solve this 282-billion-combination search space efficiently, the application employs a multi-stage optimization pipeline:
[ Random Population ] ➔ [ BFS Graph Check ] ➔ [ Parallel EPANET Sim ] ➔ [ GA Evolution ] ➔ [ Hill Climbing Local Search ] ➔ [ Global Optimum ]

1. **Graph Theory Validity Checking (BFS):**
   * Before sending candidate pipe configurations to EPANET, the script constructs an adjacency graph and executes a **Breadth-First Search (BFS)**.
   * Instantly discards structurally invalid configurations (disconnected tanks or dead-end junctions) without wasting CPU time on hydraulic simulations.

2. **Multiprocessing Parallelization:**
   * Uses Python’s `ProcessPoolExecutor` with persistent process initializers and isolated OS temporary directories (`tempfile`) to execute concurrent EPANET simulations across all available CPU cores without file IO conflicts.

3. **Genetic Algorithm (GA):**
   * **Selection:** 3-Way Tournament Selection.
   * **Crossover:** Uniform Crossover to preserve spatial pipe contiguousness.
   * **Adaptive Mutation & Population Resets:** Features an automated population reset ("Asteroid Impact") when stagnation occurs to force global exploration.

4. **Steepest Ascent Hill Climbing (Local Search):**
   * Once the GA converges, a local search exhaustively tests all single-pipe diameter permutations ($24 \times 2 = 48$ neighbors per step) to mathematically guarantee a discrete local optimum.

---

## 💻 Installation & Usage

### 1. Prerequisites & Installation
Ensure you have Python 3.10+ installed. Clone the repository and install required dependencies:

```code
git clone https://github.com/omeeyu/pipe-network-optimizer.git
cd pipe-network-optimizer
pip install -r requirements.txt
```

2. Run the Optimization Routine
Ensure pipe_network.inp is present in the root directory, then execute:
```bash
python optimizer.py
```
🛠️ Tech Stack
Language: Python 3.10+
Hydraulic Modeling: EPANET 2.2 / WNTR (Water Network Tool for Resilience)
Optimization & Math: NumPy, Genetic Algorithms, Steepest Ascent Hill Climbing
Graph Algorithms: Breadth-First Search (BFS) Connectivity Analysis
Concurrency: Python multiprocessing (ProcessPoolExecutor)
