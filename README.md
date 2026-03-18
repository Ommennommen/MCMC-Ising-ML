# 2D Ising Model — MCMC + Machine Learning

A Python and C++ implementation of MCMC data generation and neural network analysis for the 2D Ising model. Originally developed as an undergraduate research project; the code and accompanying report have since been adopted as a teaching resource.

The project reproduces the results of Kashiwa, Kikuchi, and Tomiya (2019), *"Phase transition encoded in neural network"*, and investigates what physical information is encoded in the weight matrices of trained networks.

## Physics

The Ising model is a lattice of magnetic spins, each ±1, governed by the Hamiltonian:

$$H = -J \sum_{\langle i,j \rangle} s_i s_j$$

summed over nearest-neighbour pairs with $J = 1$ and periodic boundary conditions. The model undergoes a second-order phase transition at the exact critical temperature:

$$T_c = \frac{2}{\ln(1 + \sqrt{2})} \approx 2.269$$

- **Below $T_c$**: spins align, forming ordered ferromagnetic domains
- **Above $T_c$**: thermal fluctuations dominate, disordered paramagnetic state
- **Near $T_c$**: diverging susceptibility and specific heat

## What the networks learn

Two architectures are trained to predict temperature from spin configurations:

**Feed-Forward Neural Network (FFNN):** The first layer output is linearly proportional to the magnetisation of the input configurations. The second layer weights encode the phase transition directly — there is a sharp structural change in the weights at $T_c$, allowing the critical temperature to be read off without explicit knowledge of the physics.

**Convolutional Neural Network (CNN):** In contrast to the FFNN, the first layer output is proportional to the *energy* rather than the magnetisation. The fully-connected layer weights are proportional to the free energy of the model, confirmed by comparison with Onsager's exact analytical solution.

The key result is that different architectures extract different physical quantities as internal representations, even when trained on the same task.

## File Structure

```
MCMC-Ising-ML/
├── cpp/
│   ├── main.cpp      # Simulation loop, data generation, CSV output
│   ├── lattice.cpp   # Lattice implementation and physics functions
│   └── lattice.h     # Struct definition and function declarations
├── MCMC_config_generation_for_Ising.py   # Python reference implementation
│                                         # (slower; useful for cross-checking)
├── Feed-Forward_NN_for_Ising_Model.py    # FFNN training and weight matrix analysis
├── Convolutional_NN_for_Ising_Model.py   # CNN training, energy analysis, and
│                                         # comparison to Onsager free energy
├── data/                                 # CSV files (generated — not tracked)
├── report.pdf                            # Full project report
└── README.md
```

## Usage

**Step 1 — Generate training and test data (recommended: C++):**
```bash
cd cpp
g++ -std=c++14 main.cpp lattice.cpp -o MCMC
./MCMC
```
Produces `ising_configs.csv` (42,000 configurations), `ising_temps.csv`, `test_ising_configs.csv` (8,400 configurations), `test_ising_temps.csv`, and the four thermodynamic observable CSVs. Move these to the root directory before running the Python scripts.

Alternatively, the Python script can generate the training data (much slower):
```bash
python MCMC_config_generation_for_Ising.py
```

**Step 2 — Train the FFNN:**
```bash
python Feed-Forward_NN_for_Ising_Model.py
```
Expects `ising_configs.csv`, `ising_temps.csv`, `test_ising_configs.csv`, and `test_ising_temps.csv` in the working directory.

**Step 3 — Train the CNN:**
```bash
python Convolutional_NN_for_Ising_Model.py
```
Expects the same four CSV files.

## Parameters

C++ parameters are set at the top of `main.cpp`. Python parameters are set at the top of `MCMC_config_generation_for_Ising.py`.

| Parameter | Default | Description |
|---|---|---|
| `N` | 16 | Lattice size ($N \times N$) |
| `nT` | 21 | Number of temperature points |
| `NC` | 2000 (train) / 400 (test) | Configurations per temperature |
| `eqSteps` | 256 | MC sweeps for equilibration |
| `mcSteps` | 512 | MC sweeps for observable measurement |

Temperature range is 1.0 to 4.0, spanning the critical temperature $T_c \approx 2.269$.

## Results

The FFNN achieved 13.4% temperature prediction accuracy (theoretical upper bound: 40.1%). The CNN achieved 26.3% on the same data. The low accuracy is a consequence of the small lattice size and limited training data — the purpose of this project was to analyse what the networks *learn*, not to maximise prediction accuracy. Results vary slightly between runs due to the stochastic nature of the simulation.

## Requirements

```
numpy
matplotlib
tqdm
tensorflow
scipy
```

## Reference

Kashiwa, Kikuchi, Tomiya. *Phase transition encoded in neural network*. PTEP, 2019. DOI: 10.1093/ptep/ptz082