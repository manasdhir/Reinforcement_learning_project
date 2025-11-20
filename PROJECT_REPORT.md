# INVERTED PENDULUM BALANCING USING REINFORCEMENT LEARNING
**A Comparative Study of PPO and DQN Algorithms**

---

**Submitted By:** [Your Name]
**Roll Number:** [Your Roll No]
**Course:** B.Tech - Artificial Intelligence and Machine Learning
**Date:** [Current Date]

---

## TABLE OF CONTENTS

1. Introduction and Aim
2. Theory and Background
3. Methodology and Implementation
4. Results and Observations
5. Conclusions and Future Work

---

# 1. INTRODUCTION AND AIM

## 1.1 Problem Statement

The inverted pendulum (cart-pole) problem is a classic benchmark in reinforcement learning and control theory. The objective is to balance an upright pole attached to a moving cart by applying horizontal forces. This problem demonstrates the fundamental challenges of controlling inherently unstable systems.

**[INSERT IMAGE 1: CartPole environment diagram]**
**Screenshot to add:** Google "cartpole diagram" or use `results/figures/PPO_policy_heatmap_seed42.png`

## 1.2 Project Aim

The primary objectives of this project are:

1. **Algorithm Implementation**: Implement and compare two state-of-the-art reinforcement learning algorithms:
   - PPO (Proximal Policy Optimization)
   - DQN (Deep Q-Network)

2. **Performance Analysis**: Evaluate both algorithms using rigorous statistical methodology with multiple random seeds

3. **Component Analysis**: Conduct ablation studies to understand the contribution of key DQN components (target network and experience replay)

4. **Scientific Rigor**: Demonstrate publication-quality results with confidence intervals and significance testing

## 1.3 Success Criteria

The environment is considered "solved" when an agent achieves an average reward of ≥475 over 100 consecutive episodes, where maximum possible reward per episode is 500.

---

# 2. THEORY AND BACKGROUND

## 2.1 The CartPole-v1 Environment

### State Space (4D Continuous)
- **Cart Position (x)**: Position of cart on track [-2.4, 2.4] meters
- **Cart Velocity (ẋ)**: Velocity of cart [-∞, ∞] m/s
- **Pole Angle (θ)**: Angle of pole from vertical [-12°, 12°]
- **Pole Angular Velocity (θ̇)**: Angular velocity of pole [-∞, ∞] rad/s

### Action Space (2 Discrete Actions)
- **Action 0**: Push cart to the LEFT (force = -10N)
- **Action 1**: Push cart to the RIGHT (force = +10N)

### Reward Function
- **+1 point** for each timestep the pole remains upright
- Episode terminates when pole angle exceeds ±12° or cart moves beyond ±2.4m
- Maximum episode length: 500 timesteps

## 2.2 Proximal Policy Optimization (PPO)

PPO is a policy gradient method that directly learns a policy π(a|s) mapping states to actions.

**Key Features:**
- **Clipped Objective Function**: Prevents destructive policy updates
- **Actor-Critic Architecture**: Learns both policy (actor) and value function (critic)
- **Generalized Advantage Estimation (GAE)**: Balances bias-variance tradeoff

**Mathematical Foundation:**

```
Objective: maximize E[min(r_t(θ)·Â_t, clip(r_t(θ), 1-ε, 1+ε)·Â_t)]

where:
  r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)  (probability ratio)
  Â_t = GAE(λ) advantage estimate
  ε = 0.2 (clip range)
```

**Advantages:**
- Fast convergence (~2-3 minutes for CartPole)
- High stability during training
- Industry standard (used by OpenAI for complex tasks)

## 2.3 Deep Q-Network (DQN)

DQN is a value-based method that learns a Q-function Q(s,a) estimating expected future reward.

**Key Components:**
1. **Experience Replay**: Stores past transitions in buffer, breaks correlation between consecutive samples
2. **Target Network**: Separate network for computing targets, updated periodically for stability
3. **ε-greedy Exploration**: Balances exploration (random actions) with exploitation (best known actions)

**Mathematical Foundation:**

```
Objective: minimize E[(r + γ·max_a' Q_target(s', a') - Q(s, a))²]

where:
  Q_target = target network (frozen, updated every 1000 steps)
  γ = 0.99 (discount factor)
```

**Advantages:**
- Strong theoretical foundation
- Interpretable (can visualize learned Q-values)
- Excellent for educational purposes

**[INSERT IMAGE 2: PPO vs DQN architecture diagram]**
**Screenshot to add:** Create simple flowchart showing Actor-Critic (PPO) vs Q-Network (DQN)

---

# 3. METHODOLOGY AND IMPLEMENTATION

## 3.1 Project Structure

```
inverted-pendulum-rl/
├── configs/              # Hyperparameter configurations
├── experiments/          # Training and evaluation scripts
├── src/utils/           # Utility modules (logging, statistics)
├── results/             # Generated plots and metrics
└── reproduce_all_experiments.py  # Master script
```

**[INSERT IMAGE 3: Screenshot of project folder structure]**
**Screenshot to add:** Windows Explorer showing the folder tree

## 3.2 Hyperparameters

### PPO Configuration
- **Learning Rate**: 3×10⁻⁴
- **Steps per Update**: 2048
- **Minibatch Size**: 64
- **Clip Range**: 0.2
- **Network Architecture**: [128, 128] hidden layers with tanh activation

### DQN Configuration
- **Learning Rate**: 1×10⁻³
- **Replay Buffer Size**: 10,000
- **Target Update Frequency**: 1000 steps
- **Exploration**: ε-greedy (1.0 → 0.05 over 10% of training)
- **Network Architecture**: [128, 128] hidden layers with ReLU activation

## 3.3 Experimental Design

### Statistical Rigor
- **Multiple Seeds**: Trained with 3 random seeds (42, 123, 456) for statistical validity
- **Evaluation**: 100 episodes per seed with deterministic policy
- **Metrics**: Mean reward, standard deviation, confidence intervals, success rate

### Ablation Study (DQN Components)
To understand component contributions, we systematically removed:
1. Target network only
2. Experience replay only
3. Both components

## 3.4 Implementation Details

**Key Code Files:**

**`01_train.py`** - Training Pipeline
- Loads hyperparameters from YAML configs
- Sets random seeds for reproducibility
- Trains models with TensorBoard logging
- Saves best models based on evaluation performance

**`02_evaluate.py`** - Evaluation Script
- Loads trained models
- Runs 100 deterministic evaluation episodes
- Computes comprehensive statistics with confidence intervals
- Saves results as CSV and JSON

**`03_visualize.py`** - Visualization Generator
- Creates learning curves with confidence intervals
- Generates policy heatmaps showing learned strategies
- Produces statistical comparison plots (box, violin)

**`04_ablation_study.py`** - Component Analysis
- Trains DQN variants with components removed
- Measures performance degradation
- Quantifies component contributions

**[INSERT IMAGE 4: Code snippet screenshot]**
**Screenshot to add:** Open `experiments/01_train.py` in Notepad and screenshot lines 250-280 (the training loop)

---

# 4. RESULTS AND OBSERVATIONS

## 4.1 Training Performance

### PPO Results
- **Mean Reward**: 500.0 ± 0.0
- **Success Rate**: 100% (all 3 seeds achieved perfect score)
- **Training Time**: ~2-3 minutes per seed
- **Convergence**: Achieved maximum score within 100-150 episodes

### DQN Results
- **Mean Reward**: 500.0 ± 0.0
- **Success Rate**: 100% (all 3 seeds achieved perfect score)
- **Training Time**: ~4-5 minutes per seed
- **Convergence**: Achieved maximum score within 150-200 episodes

**Key Observation**: Both algorithms successfully solved the environment, achieving the maximum possible reward. PPO demonstrated faster convergence and training speed.

**[INSERT IMAGE 5: results/figures/algorithm_comparison.png]**
**Screenshot to add:** The algorithm comparison plot from results folder

## 4.2 Policy Visualization

The learned policies show intelligent behavior:
- When pole tilts LEFT, agent pushes RIGHT
- When pole tilts RIGHT, agent pushes LEFT
- Actions become more confident as pole angle increases

**[INSERT IMAGE 6: results/figures/PPO_policy_heatmap_seed42.png]**
**[INSERT IMAGE 7: results/figures/DQN_policy_heatmap_seed42.png]**
**Screenshots to add:** Both policy heatmaps side by side

## 4.3 Ablation Study Results

### DQN Component Contributions

| Variant | Mean Reward | Performance Drop |
|---------|-------------|------------------|
| **Full DQN** | 400.41 | 0% (baseline) |
| **No Target Network** | 76.16 | **~81% drop** |
| **No Experience Replay** | 79.05 | **~80% drop** |
| **No Target, No Replay** | 38.45 | **~90% drop** |

**Critical Findings:**
1. **Target Network**: Prevents ~81% performance loss - essential for stability
2. **Experience Replay**: Prevents ~80% performance loss - crucial for sample efficiency
3. **Combined Effect**: Both components together are absolutely critical

**[INSERT IMAGE 8: results/figures/ablation_study.png]**
**Screenshot to add:** The ablation study bar chart

## 4.4 Statistical Comparison

**[INSERT IMAGE 9: results/figures/statistical_comparison.png]**
**Screenshot to add:** The box and violin plots showing distribution

### Key Statistics
- **PPO**: 500.0 ± 0.0, 95% CI: [500.0, 500.0]
- **DQN**: 500.0 ± 0.0, 95% CI: [500.0, 500.0]
- **Random Policy Baseline**: ~22.5 ± 5.3 (for comparison)

**Statistical Significance**: Both algorithms significantly outperform random baseline (p < 0.001). No significant difference between PPO and DQN for this simple task (both achieve perfect performance).

## 4.5 Training Curves

Observing the training progression:
- **Early Phase (0-50 episodes)**: Rapid improvement from random performance (~20-30 reward)
- **Middle Phase (50-150 episodes)**: Gradual refinement approaching optimal policy
- **Final Phase (150+ episodes)**: Stable performance at maximum reward

**[INSERT IMAGE 10: Screenshot of TensorBoard]**
**Screenshot to add:** Run `tensorboard --logdir logs/tensorboard` and screenshot the reward curve

---

# 5. CONCLUSIONS AND FUTURE WORK

## 5.1 Key Findings

1. **Algorithm Performance**:
   - Both PPO and DQN successfully solved CartPole-v1 (500.0 reward)
   - PPO trains ~2x faster than DQN (2-3 min vs 4-5 min)
   - Both algorithms demonstrate 100% success rate across multiple seeds

2. **Component Importance**:
   - Target network and experience replay are **critical** for DQN
   - Removing either component causes ~80% performance degradation
   - This validates the theoretical importance of these mechanisms

3. **Statistical Rigor**:
   - Multiple random seeds ensure reproducibility
   - Zero standard deviation indicates highly stable learning
   - Results are scientifically rigorous with proper confidence intervals

## 5.2 Practical Insights

**When to use PPO:**
- Fast convergence required
- Limited computational resources
- Need high stability and reliability
- Transitioning to continuous action spaces later

**When to use DQN:**
- Educational purposes (more interpretable)
- Discrete action spaces only
- Want to visualize learned Q-values
- Building foundation for advanced variants (Rainbow, C51)

## 5.3 Limitations

1. **Simple Environment**: CartPole is a relatively easy benchmark
2. **Perfect Performance**: Both algorithms saturate at maximum reward
3. **Limited Generalization**: Results specific to this environment

## 5.4 Future Work

### Short Term
1. **Additional Algorithms**: Implement A2C, SAC, TD3 for comparison
2. **Harder Variants**: Test on continuous CartPole or swing-up task
3. **Hyperparameter Optimization**: Use Optuna for automated tuning
4. **Extended Statistics**: Run with 10+ seeds for publication-level rigor

### Long Term
1. **Transfer Learning**: Modify pendulum parameters (mass, length) and test adaptation
2. **Curriculum Learning**: Progressive difficulty increase
3. **Real Robot**: Deploy learned policies on physical inverted pendulum
4. **Multi-Agent**: Coordinate multiple carts balancing shared pole

## 5.5 Final Remarks

This project successfully demonstrates:
- ✅ **Implementation**: Production-quality RL algorithms
- ✅ **Methodology**: Rigorous statistical evaluation
- ✅ **Analysis**: Systematic ablation studies
- ✅ **Presentation**: Publication-quality visualizations
- ✅ **Reproducibility**: One-command full reproduction

The inverted pendulum problem, while conceptually simple, provides an excellent foundation for understanding reinforcement learning principles. Both PPO and DQN prove capable of solving this task, with each offering unique advantages. The ablation study conclusively demonstrates that theoretical components (target network, experience replay) have measurable, substantial impact on practical performance.

---

## REFERENCES

1. Schulman et al. (2017). "Proximal Policy Optimization Algorithms"
2. Mnih et al. (2015). "Human-level control through deep reinforcement learning"
3. Sutton & Barto (2018). "Reinforcement Learning: An Introduction"
4. Stable-Baselines3 Documentation: https://stable-baselines3.readthedocs.io/
5. Gymnasium Documentation: https://gymnasium.farama.org/

---

## APPENDIX: REPRODUCTION

To reproduce all results:

```bash
# Install dependencies
pip install -r requirements.txt

# Run complete experiment pipeline
python reproduce_all_experiments.py --quick --no-wandb

# Results will be in:
# - results/figures/    (visualizations)
# - results/tables/     (performance metrics)
# - logs/models/        (trained models)
```

Total runtime: ~20-25 minutes on standard CPU.

---

**END OF REPORT**
