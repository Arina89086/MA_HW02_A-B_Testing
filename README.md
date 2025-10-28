# A/B Testing with Epsilon-Greedy and Thompson Sampling

## Overview
This project implements an A/B testing experiment using two algorithms:
1. **Epsilon-Greedy** (with decaying epsilon 1/t)
2. **Thompson Sampling** (with Beta distribution for bandit rewards)

We have four advertisement options (bandits) with rewards `[1, 2, 3, 4]` and run **20,000 trials** for each algorithm.

---

## Files in the Project
- `Bandit.py` : Main Python code implementing the Bandit abstract class, Epsilon-Greedy, Thompson Sampling, and visualization.
- `data/eg_rewards.csv` : Rewards recorded for Epsilon-Greedy.
- `data/ts_rewards.csv` : Rewards recorded for Thompson Sampling.
- `plots/learning_curve.png` : Learning curve plot for each algorithm.
- `plots/comparison_plot.png` : Comparison of cumulative rewards and regrets between the two algorithms.
- `requirements.txt` : Python package requirements.
- `README.md` : This file.

---

## How to Run
1. Make sure Python 3.x is installed.
2. Install required packages:

```bash
pip install -r requirements.txt
```

## The Program Will

- Run **Epsilon-Greedy** and **Thompson Sampling** experiments.  
- Save rewards to CSV files (`eg_rewards.csv` and `ts_rewards.csv`).  
- Show learning curves for each algorithm (`learning_curve.png`).  
- Show comparison plots of cumulative rewards and regrets (`comparison_plot.png`).  
- Print cumulative reward and regret for each algorithm in the terminal.  

---

## Code Structure

### Bandit Abstract Class
- Defines the abstract methods: `__init__()`, `__repr__()`, `pull()`, `update()`, `experiment()`, `report()`.  
- Must not be removed; can be extended by algorithms.  

### EpsilonGreedy Class
- Inherits from Bandit.  
- Uses epsilon-greedy strategy with decaying epsilon `1/t`.  
- Updates estimated rewards incrementally.  
- Stores rewards, regrets, and prints final results.  

### ThompsonSampling Class
- Inherits from Bandit.  
- Uses Thompson Sampling with Beta distribution for reward sampling.  
- Updates successes and failures for each bandit.  
- Stores rewards, regrets, and prints final results.  

### Visualization Class
- `plot1(bandit_obj)` : Shows learning curve (linear and log scale) for a single algorithm.  
- `plot2(eg_obj, ts_obj)` : Compares cumulative rewards and cumulative regrets for both algorithms.  
- Automatically saves plots as PNG files in the project folder.  

---

## Bonus: Better Implementation Plan

To improve the current A/B testing implementation, the following enhancements are suggested:

- **Vectorized operations** – Use NumPy arrays to handle multiple trials and bandits at once, reducing runtime.  
- **Flexible Bandit class** – Allow bandit rewards to be any length or distribution, with options for Bernoulli or Gaussian rewards.  
- **Dynamic epsilon scheduling** – Use `epsilon = epsilon0 / (1 + decay * t)` for better control of exploration vs exploitation.  
- **Thompson Sampling improvements** – Use a Gaussian posterior with known precision for Gaussian rewards, matching the true reward distribution more accurately.  
- **Centralized visualization** – Combine all plots in a single figure and add confidence intervals to visualize uncertainty.  
- **Logging & CSV enhancements** – Log intermediate statistics every N trials and store algorithm parameters (epsilon, precision) in the CSV for reproducibility.  

These improvements make the code more efficient, flexible, and easier to analyze while providing clearer insights into algorithm performance.  

---

## Requirements

- **Python 3.x**  
- Packages: `numpy`, `pandas`, `matplotlib`, `loguru==0.7.2`  

Install with:

```bash
pip install -r requirements.txt
```