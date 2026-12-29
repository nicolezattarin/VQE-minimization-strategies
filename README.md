<p align="center">
  <img src="assets/cover.png" alt="Cover: spheres rolling towards the minimum of an energy landscape" width="100%" />
</p>

# VQE Minimization Strategies

Which optimizer works best for a Variational Quantum Eigensolver (VQE)? This project compares many of them on the same problem: finding the ground state of a quantum system. It was developed by Nicole Zattarin at the University of Milan. The full study is in the [thesis](thesis.pdf).

## Background

Quantum computers could solve problems that are out of reach for classical ones, but the devices available today are affected by noise and decoherence. Variational quantum algorithms are designed for these devices. A quantum circuit with adjustable parameters computes the energy of a state, and a classical optimizer changes the parameters to lower it.

The choice of the optimizer has a strong effect on the result, and it is the subject of this project. All the quantum circuits are simulated on classical computers with [Qibo](https://github.com/qiboteam/qibo).

## The problem

We look for the ground state of the XXZ Hamiltonian of the Heisenberg model with [Qibo's VQE](https://qibo.readthedocs.io/en/stable/). The circuit uses only RY rotations and CZ gates between neighbouring qubits. This is the version for 8 qubits, where the red box marks one layer:

<p align="center">
  <img src="results/images/varlayer.png" alt="Variational circuit for 8 qubits, with one layer marked in red" width="300" />
</p>

Qibo can also compute the exact ground state energy, so we can measure the accuracy as $\log(1/\varepsilon)$, where $\varepsilon$ is the difference between the VQE result and the exact value. Higher is better.

We repeat the simulations with different numbers of qubits and layers. The systems have fewer than 15 qubits, so each simulation runs on a single thread. With systems this small, running in parallel can be slower.

## Strategies

| Strategy | Description |
| --- | --- |
| SciPy | The optimizers of [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) |
| iMinuit | A Python interface to Minuit2, the C++ library maintained by the ROOT team at CERN |
| CMA-ES | Covariance matrix adaptation evolution strategy |
| Genetic algorithm | [Our own implementation](optimizers/genetic.py), based on [DEAP](https://deap.readthedocs.io/en/master/) |
| Hyperparameter optimization | [Optuna](https://optuna.org) used directly as an optimizer |
| SPSA | [Simultaneous perturbation stochastic approximation](https://www.jhuapl.edu/spsa/). It estimates the gradient with only two measurements per iteration |
| Adiabatically assisted VQE | Starts from a simple Hamiltonian with a known solution, and changes it step by step into the target one. Each step starts from the parameters found in the previous one |
| Training one layer at a time | Keeps the whole circuit fixed except for one layer, and repeats over all the layers until the result converges |

## Usage

The code is written for an older version of Qibo, which still includes `qibo.abstractions`.

```bash
git clone https://github.com/nicolezattarin/VQE-minimization-strategies.git
cd VQE-minimization-strategies
python main.py --nqubits 4 --method spsa --training vqe
```

| Option | Meaning |
| --- | --- |
| `--nqubits` | Number of qubits |
| `--startnlayers`, `--nstep` | Number of layers to start from, and number of steps |
| `--method` | Optimizer |
| `--training` | `vqe`, `aavqe` (adiabatically assisted) or `singlelayer` |
| `--seed` | Seed for the initial parameters |
| `--dir` | Folder for the results |

## Results

[RESULTS.md](results/RESULTS.md) discusses all the results. Here are two examples.

The first compares gradient-based optimizers on a circuit with 4 qubits. The error bars come from repeating each simulation with different initial parameters. These algorithms depend only weakly on the starting point. BFGS and SPSA vary the most, but their bands stay within ±2.

<p align="center">
  <img src="results/images/error_gradientbased_vqe.png" alt="Accuracy of the gradient-based optimizers with 4 qubits" width="800" />
</p>

The second shows how the quantum state moves towards the ground state during the optimization, with the `trust-constr` algorithm:

<p align="center">
  <img src="results/images/trust-constr_4q_gif.gif" alt="Animation of the quantum state moving towards the ground state" width="500" />
</p>

<details>
<summary>Hardware used for the simulations</summary>

- **[LCM cluster](https://lcm.mi.infn.it/il-laboratorio/la-struttura/), University of Milan.** 920 cores in total, up to 48 per node, and 1,150 GB of memory. Execution times are stable, thanks to the scheduler and the number of machines.
- **Montblanc private server.** 64 threads and 125 GB of memory. It is faster than the cluster but less stable, because other jobs can run at the same time.
- **Local computer.** 2.3 GHz quad-core Intel Core i5.

</details>

## Repository structure

| Path | Content |
| --- | --- |
| [`main.py`](main.py) | Runs the simulations |
| [`myvqe.py`](myvqe.py) | VQE with the additional optimizers |
| [`AAVQE.py`](AAVQE.py) | Adiabatically assisted VQE |
| [`traininglayer.py`](traininglayer.py) | Training of one layer at a time |
| [`ansatz.py`](ansatz.py) | The variational circuit |
| [`parameters_evolution.py`](parameters_evolution.py) | Evolution of the parameters during the optimization |
| [`optimizers/`](optimizers) | Genetic algorithm, particle swarm, SPSA and others |
| [`tuners/`](tuners) | Tuning of the circuit architecture and of SPSA |
| [`results/`](results) | Results and figures |

## License

Released under the [GNU General Public License](LICENSE).
