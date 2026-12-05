# Northstar: A Reproducible PPO Testbed for Discrete-Action Navigation in Procedurally Generated 2D Environments

**Author:** Mahanth Maripudi

**Document type:** Technical research paper (self-published technical report; not peer reviewed)

**Version:** 1.0

**Date:** 5 December 2026

**Artifacts:** source repository `Northstar`, experiment archive `northstar_reports/`, figures in `paper/figures/`

---

## Abstract

Northstar is a small, self-contained reinforcement-learning system in which a car-like agent must drive to a goal in a randomly generated two-dimensional map using four discrete actions (forward, backward, left, right). This paper documents the system as it is actually implemented, derives the mathematics that the code performs, and analyses twelve training sessions, eleven of which have complete records, that together consumed approximately 89.8 hours of wall-clock time on a single four-core CPU machine (an Intel Core i5, fourth generation, with 16 GB of RAM, as reported by the operator; the experiment records themselves register only the four logical cores and no memory figure).

The learning algorithm is Proximal Policy Optimisation with generalised advantage estimation, a shared-trunk multilayer perceptron with two hidden layers of 128 units (22,277 parameters), and a 39-dimensional observation vector built from pose, velocity, goal bearing, a collision flag, the previous action, and 24 range sensors. The environment is a kinematic bicycle model integrated at 100 ms with four physics substeps over 64 m x 64 m maps produced by three procedural generators, each map validated for solvability by a breadth-first flood fill over an inflated occupancy grid.

Across the runs, training success rose from 0.00 to a last-400-episode mean of 0.698, mean episode reward from -24.6 to +63.0, and mean completion time of successful episodes to 9.8 s. On a fixed 24-episode evaluation set (12 easy and 12 medium maps, disjoint from the training seed stream) the best checkpoint, promoted at iteration 307,690, solved every episode. Three findings are negative and are reported as such: (i) training success did not trend upward over the final ~260,000 iterations (60 of the 67 hours); (ii) that perfect evaluation score occurred in 575 of 26,083 evaluation blocks (2.2 %) and is a peak of a noisy estimator, not a plateau; (iii) evaluation after the first run never included the hard or extreme map presets, so the claim "solves the task" is restricted to two of four difficulty levels. Collisions, not time-outs, account for essentially all residual failure (30.0 % of the final training window against 0.25 % time-outs).

The contributions are methodological rather than algorithmic. No new learning algorithm, network architecture, or environment mechanism is proposed: PPO, GAE, orthogonal initialisation, the kinematic bicycle model and the separating-axis test are prior art and are attributed as such. What Northstar contributes is (a) an auditable, deterministic implementation in which every reward term, seed stream and metric is inspectable, (b) a complete experimental record that includes failures, (c) a documented list of deviations between the code and its own documentation, and (d) a reproducible protocol with a disjoint evaluation seed stream and a recorded statistical caveat about evaluation sample size.

**Keywords:** reinforcement learning; proximal policy optimisation; generalised advantage estimation; procedural content generation; autonomous navigation; reproducibility; negative results; kinematic bicycle model

---

## 1. Introduction

Reinforcement learning (RL) research, surveyed in [37], is dominated by systems whose scale makes independent verification difficult: thousands of parallel environments, GPU-years of optimisation, and evaluation protocols that are often incompletely reported [30], [31]. A complementary research strategy is to build small systems whose every component can be read, re-derived and re-measured by a single person on commodity hardware, and to report what such systems can and cannot learn.

Northstar is such a system. It places a car with bicycle kinematics in a procedurally generated 2D map, gives the agent four discrete actions and a 39-dimensional observation vector, and trains a small actor-critic network with PPO. The project was developed as an engineering and learning exercise, not as a claim of novelty; its design goal was that the entire pipeline, simulator, environment, learner, evaluation harness and experiment recorder, run on a laptop-class CPU and produce records that can be audited after the fact.

This paper has three purposes. First, it documents the system precisely: what is implemented, with which equations and constants, and what is *not* implemented despite being suggested by the project's framing (in particular, no evolutionary or population-based method exists anywhere in the code). Second, it reports the experiments that were actually run, including the ones that failed to show improvement, and quantifies the uncertainty that the evaluation protocol leaves. Third, it separates Northstar's genuine engineering contributions from the standard techniques it reuses.

The intended capabilities of the project, as stated by its author before implementation, were: learning to navigate randomly generated environments; handling walls and obstacles; learning smooth movement; understanding four movement directions; learning through repeated interaction; and exploring evolutionary as well as reinforcement-learning approaches. Section 4 evaluates each of these against the implementation, and the answer is not uniform: the first five are implemented and measured, and the sixth is not implemented at all.

### 1.1 Summary of findings

| # | Finding | Evidence |
|---|---|---|
| F1 | A 22,277-parameter PPO agent learns the task from scratch on one CPU in ~20 h of wall clock (22.4 h, 82.5 M steps) | Section 14.1, Figure 3 |
| F2 | Final training-window success is 0.698 with 0.300 collisions and 0.0025 time-outs | §14.1 |
| F3 | The best promoted checkpoint solved 24/24 fixed evaluation episodes | §14.2 |
| F4 | No upward trend in training success over the last ~260 k iterations | Figure 4, §14.1 |
| F5 | Perfect evaluation occurs in 2.2 % of 26,083 evaluation blocks; it is a distribution peak, not a plateau | §14.2 |
| F6 | Hard and extreme maps were evaluated only once, by an essentially untrained policy (hard: 0.00) | §14.3 |
| F7 | Three independent 2-iteration runs reproduce to five decimal places | §14.5 |
| F8 | Resuming from a converged policy with a constant learning rate degrades it before partial recovery | Figure 6 |
| F9 | Maze maps violate the configured minimum start-goal distance in 21 of 50 seeds because of a documented relaxation fallback | §11.2 |

## 2. Research Motivation

Three motivations drove the work.

**Auditability at small scale.** A system of this size can be verified end to end: the observation vector has 39 named components, the network has 22,277 parameters, each reward term is logged separately, and every seed is derived by a documented hash. This makes it possible to state precisely which mathematical operation produced a number, which is rarely true of large RL stacks.

**The cost of hidden implementation details.** Small changes in RL implementations, such as advantage normalisation, observation clipping, gradient clipping, or the treatment of time-limit truncation, can change results substantially [32], [33]. A compact system in which those choices are explicit, and in which the effect of several of them is visible in the logs, is a useful complement to large benchmarks.

**The value of recorded negative results.** The experiment archive for this project contains more failures than successes: a 150-iteration run at 12 % success, a 400-iteration run at 12.5 %, an interrupted 315-iteration run, a 54-iteration restart at 0.85 %, and a 67-hour run whose training-window success never exceeded roughly 0.75. Reporting only the final checkpoint would misrepresent how the system behaves.

## 3. Problem Statement

Let $\mathcal{M}$ be a distribution over maps, each map $m = (W_m, s_0, g, r_g)$ consisting of a set of axis-aligned wall rectangles $W_m$, a start pose $s_0 = (x_0, y_0, \psi_0)$, a goal point $g$, and a goal radius $r_g$. The agent observes $o_t \in \mathbb{R}^{39}$, chooses $a_t \in \{0,1,2,3\}$, and receives a scalar reward $r_t$. The objective is to find parameters $\theta$ that maximise the expected discounted return

$$
J(\theta) = \mathbb{E}_{m \sim \mathcal{M}} \; \mathbb{E}_{\tau \sim p_\theta(\tau \mid m)} \left[ \sum_{t=0}^{T} \gamma^{t} r_t \right],
$$

where the trajectory ends at $T$ when the car reaches the goal, collides, or exceeds $H = 600$ control steps.

Three properties make this problem non-trivial. The task is *partially observed*: the agent sees 24 range measurements over a 220° field of view and a goal bearing, but not the map. Reward is *sparse at the episode level* (a single terminal bonus) and must be supplemented by shaping, which introduces the risk of reward hacking. And the map distribution is *non-stationary across resets*: every episode draws a new map, so the agent must generalise rather than memorise, but the distribution is also fixed by the preset, so generalisation is only ever measured within it.

## 4. Research Objectives and Their Status

| ID | Objective | Status | Evidence |
|---|---|---|---|
| O1 | Navigate randomly generated maps with walls and obstacles | Achieved on easy/medium; untested on hard/extreme after training | Sections 14.2, 14.3 |
| O2 | Learn smooth motion with four discrete actions | Achieved by construction: actuators are rate-limited, so actions set targets rather than velocities; the learned policy reaches 4.5 m/s mean speed on successful episodes | Sections 11.4, 14.1 |
| O3 | Learn from repeated interaction only (no demonstrations, no map priors) | Achieved: training is on-policy from randomly initialised weights | Sections 10, 12 |
| O4 | Quantify learning efficiency on commodity hardware | Achieved for one machine configuration | Section 14.4 |
| O5 | Explore evolutionary learning in addition to RL | **Not achieved.** No population, selection, crossover, mutation or fitness function exists in the code | Section 5.6, Appendix G |
| O6 | Produce an auditable, reproducible experimental record | Partially achieved: the runs are deterministic and documented, but the archived copy lacks model weights, charts and CSV exports | Sections 14.5, 16.3 |
| O7 | Establish statistical confidence in the reported performance | **Not achieved.** One training seed, 24 evaluation episodes, no confidence intervals | Sections 14.8, 16.1 |

Objective O5 deserves emphasis because the project's framing mentions evolutionary learning. The repository contains no evolutionary trainer. The strings "generation" and "evolution" appear only in (i) an experiment-recorder directory name `generation_champions`, which is created empty, and (ii) a report template section that is hard-coded to print "not applicable" for every evolutionary quantity. The name Northstar therefore refers to a goal (a navigation target), not to a population method.

## 5. Related Work and Literature Review

### 5.1 Policy-gradient and actor-critic methods

The REINFORCE estimator [2] provides the unbiased gradient $\nabla_\theta J = \mathbb{E}[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \hat{A}_t]$, and the actor-critic architecture [3] replaces the Monte-Carlo return with a learned critic, trading bias for variance. Northstar is a direct instance of this family with a shared trunk and two linear heads, the same structure used in A3C [8] and in the PPO implementations that followed [5]. Nothing in the architecture is new.

### 5.2 Trust-region and clipped policy optimisation

TRPO [4] constrains the KL divergence between successive policies and solves a constrained surrogate with conjugate gradients. PPO [5] replaces the constraint with a clipped importance ratio, which is what Northstar implements:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t(\theta)\hat{A}_t,\ \operatorname{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right].
$$

PPO has become a default because it is robust to hyper-parameters and cheap to implement; that robustness is a property of the algorithm, not a contribution of this work.

### 5.3 Advantage estimation

GAE [6] interpolates between one-step TD and Monte-Carlo advantage estimates with a parameter $\lambda$, and is used here exactly as published, including the treatment of episode boundaries. The only project-specific decision is how truncation at the 600-step limit is handled: Northstar bootstraps from $V(o_{T})$ for truncated episodes and does not bootstrap for terminated ones, which is the correct treatment discussed by [32] and implemented in most contemporary libraries.

### 5.4 Value-based and model-based alternatives

DQN [7] learns a Q-function with experience replay and a target network. Northstar does not use replay, target networks or off-policy correction; it is strictly on-policy. Model-based and planning approaches (e.g. MPC over a learned or known model, as in [17], [19]) are also not implemented; the simulator is available to the agent only through observations.

### 5.5 Navigation and driving benchmarks

End-to-end driving has a long history from ALVINN [20] through large-scale imitation [21] and the CARLA simulator [22]. Those systems learn from expert trajectories or photorealistic pixels; Northstar learns from scratch with a low-dimensional geometric observation and no demonstrations, which places it closer to classical 2D navigation benchmarks than to driving benchmarks. Its vehicle model follows the kinematic bicycle formulation analysed in [17] and [19], which is standard at low speed where tyre models become singular.

### 5.6 Evolutionary and neuroevolutionary alternatives

Genetic algorithms [23], [24], NEAT [25], novelty search [26], evolution strategies [27] and deep neuroevolution [28] are the methods the project's framing alludes to. **None of them is implemented.** In this paper they appear only as the alternative that a future version could compare against, and Section 17 states what such a comparison would require.

### 5.7 Reward shaping

Potential-based shaping [29] preserves the optimal policy; Northstar's shaping (progress, idling, stagnation penalties) is ad hoc and not potential-based, so it is not policy-invariant in theory. This is a deliberate engineering trade-off, discussed in Section 15.3, and it is the most likely source of the residual collision rate: the agent is paid for distance closed, and the penalty for hitting a wall is a constant that does not depend on speed at impact.

### 5.8 Reproducibility and statistical reporting

The literature on RL reproducibility and implementation sensitivity [30], [31], [32], [36] and on statistical rigour in benchmark comparisons [35] motivates the protocol in Section 13 and the caveats in Section 14.8. Northstar's own evaluation protocol is weaker than the recommendations of [35]: it uses 24 evaluation episodes, one training seed, and no stratified bootstrap confidence intervals.

### 5.9 Positioning

| Technique used in Northstar | Origin | Northstar's role |
|---|---|---|
| PPO clipped objective | [5] | Reimplementation |
| GAE($\lambda$) | [6] | Reimplementation with explicit truncation handling |
| Actor-critic MLP | [3], [8] | Reimplementation (39-128-128-4/1) |
| Orthogonal initialisation | [10], [11] | Reimplementation, with a documented gain deviation (Section 16.2) |
| Adam | [9] | Library call |
| Kinematic bicycle model | [17], [19] | Reimplementation with rate-limited actuators |
| Separating-axis test | [18] | Reimplementation for oriented-box vs axis-aligned-box overlap |
| Ray-segment intersection | [18] | Vectorised reimplementation |
| Recursive-backtracker maze, BFS solvability check | [23] and standard graph search | Project-specific integration |
| Disjoint derived seed streams | Project-specific (BLAKE2b hashing) | Engineering contribution |
| Observable per-term reward decomposition | Project-specific | Engineering contribution |
| Population / evolutionary method | — | **Absent** |

## 6. Theoretical Foundations

### 6.1 Markov decision process

The environment is a finite-horizon, partially observed MDP $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$ with $\mathcal{A} = \{0,1,2,3\}$ and horizon $H = 600$. Because the agent does not observe $s$ but an embedding $o = f(s)$, the formal object is a POMDP; in practice the agent is trained as if $o$ were Markov, with the 24-ray scan and the previous action supplying the missing history [1], [12], [13].

### 6.2 Return and value functions

The discounted return from step $t$ is $G_t = \sum_{k=0}^{\infty} \gamma^{k} r_{t+k}$. The state value and action value are

$$
V^{\pi}(s) = \mathbb{E}_{\pi}\left[G_t \mid s_t = s\right], \qquad Q^{\pi}(s,a) = \mathbb{E}_{\pi}\left[G_t \mid s_t = s, a_t = a\right],
$$

and the advantage $A^{\pi}(s,a) = Q^{\pi}(s,a) - V^{\pi}(s)$ measures how much better an action is than the policy's average behaviour in that state [1].

### 6.3 Policy gradient theorem

For a differentiable stochastic policy $\pi_\theta(a \mid s)$,

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\sum_{t} \nabla_\theta \log \pi_\theta(a_t \mid o_t)\, A^{\pi_\theta}(o_t, a_t)\right]. \tag{1}
$$

Equation (1) is the REINFORCE estimator [2] with the variance-reducing baseline absorbed into the advantage. Northstar never forms $G_t$ directly inside the update: it substitutes the GAE estimate $\hat{A}_t$ (Equation 6), which is the actor-critic form of the same identity [3].

### 6.4 Why a critic and why $\lambda$

Monte-Carlo advantages have low bias and high variance; one-step TD advantages have low variance and high bias. GAE [6] exponentiates the trade-off with a single parameter:

$$
\hat{A}^{\text{GAE}(\gamma,\lambda)}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^{l}\, \delta_{t+l}. \tag{2}
$$

With $\lambda = 1$ the estimator is Monte-Carlo; with $\lambda = 0$ it is one-step TD. Northstar uses $\lambda = 0.95$, $\gamma = 0.99$, so the effective horizon of the advantage recursion is $1/(1-\gamma\lambda) \approx 67$ steps (6.7 s of simulated time) and the return horizon is $1/(1-\gamma) = 100$ steps (10 s).

### 6.5 Trust region and clipping

The policy-gradient step is only valid for small changes in $\pi$. TRPO [4] enforces a KL constraint explicitly. PPO [5] instead penalises large importance ratios by clipping, which removes the second-order optimisation while empirically limiting the step. The clip range $\epsilon = 0.2$ means a sampled action's probability may move by at most a factor of 1.2 within one update before its gradient contribution is truncated.

### 6.6 Entropy regularisation

Adding $\beta \mathcal{H}[\pi_\theta(\cdot \mid o_t)]$ to the objective discourages premature collapse to a deterministic policy. Northstar uses $\beta = 0.01$; Section 14.7 shows that the measured entropy nevertheless fell from 1.38 nats (effectively uniform over four actions, $\ln 4 = 1.386$) to 0.29 nats over the long run.

### 6.7 Generalisation as distributional shift

The training distribution $\mathcal{M}$ is fixed by the preset, and every episode is a fresh sample. The agent therefore faces a *within-distribution* generalisation problem: it must map unseen geometry to actions, but it is never tested on a map family it did not train on. This is a weaker requirement than the out-of-distribution generalisation studied in [33], [34], and Section 14.3 shows that Northstar's own evaluation does not even cross difficulty presets after the first run.

## 7. Mathematical Foundations

This section states every mathematical operation that the implementation performs, in the order in which data flows. Equations marked with a tag are cited later.

### 7.1 Notation

| Symbol | Meaning | Value / units |
|---|---|---|
| $o_t$ | observation vector | $\mathbb{R}^{39}$, clipped to $[-1,1]$ |
| $a_t$ | discrete action | $\{0,1,2,3\}$ |
| $r_t$ | shaped reward | dimensionless |
| $\gamma$ | discount factor | 0.99 |
| $\lambda$ | GAE parameter | 0.95 |
| $\epsilon$ | PPO clip range | 0.2 |
| $\theta$ | policy + trunk parameters | 22,277 total |
| $\phi$ | value-head parameters | subset of $\theta$ (shared trunk) |
| $\alpha$ | learning rate | $3\times10^{-4}$, constant |
| $c_{vf}$ | value loss coefficient | 0.5 |
| $\beta$ | entropy coefficient | 0.01 |
| $\tau_{KL}$ | target KL for early stop | 0.03 |
| $\delta_{\max}$ | maximum steering angle | 0.5 rad |
| $L$ | wheelbase | 2.6 m |
| $c_d$ | drag coefficient | 0.55 s$^{-1}$ |
| $\Delta t$ | control period | 0.1 s (4 substeps of 25 ms) |

### 7.2 Observation construction

Let $W, H$ be the map dimensions, $d$ the map diagonal, $v_{\max}$ the maximum speed, $R$ the sensor range, and $\beta_g$ the bearing from the car to the goal. The 39 features are

$$
\begin{aligned}
o^{(1:4)} &= \left[\tfrac{2x}{W}-1,\ \tfrac{2y}{H}-1,\ \sin\psi,\ \cos\psi\right], \\
o^{(5:7)} &= \left[\tfrac{v}{v_{\max}},\ \tfrac{v}{v_{\max}},\ 0\right], \\
o^{(8:10)} &= \left[\tfrac{\lVert g - p\rVert}{d},\ \sin\beta_g,\ \cos\beta_g\right], \\
o^{(11)} &= \mathbb{1}[\text{collision}], \qquad o^{(12:15)} = \text{onehot}(a_{t-1}), \\
o^{(16:39)}_i &= 1 - \frac{d_i}{R}, \quad i = 1,\dots,24,
\end{aligned} \tag{3}
$$

with $\beta_g = \operatorname{wrap}(\operatorname{atan2}(g_y - y, g_x - x) - \psi)$ and the ray distances $d_i$ coming from Equation (10). Two properties of Equation (3) are worth recording because they are implementation facts rather than design claims. The lateral-velocity feature $o^{(7)}$ is identically zero: the kinematic model has no lateral slip, so $v_{\text{lat}} \equiv 0$. The longitudinal feature $o^{(6)}$ is an exact duplicate of the speed feature $o^{(5)}$. Both are deliberate placeholders for a dynamic vehicle model, and both occupy network input dimensions that carry no information in the current model.

### 7.3 Network

With $h_1 = \tanh(W_1 o + b_1)$ and $h_2 = \tanh(W_2 h_1 + b_2)$,

$$
\text{logits} = W_\pi h_2 + b_\pi \in \mathbb{R}^{4}, \qquad V(o) = w_v^{\top} h_2 + b_v \in \mathbb{R}, \tag{4}
$$

and the policy is the categorical distribution $\pi_\theta(a \mid o) = \operatorname{softmax}(\text{logits})_a$. Parameter count: $39\cdot128 + 128 = 5{,}120$; $128\cdot128 + 128 = 16{,}512$; $128\cdot4 + 4 = 516$; $128\cdot1 + 1 = 129$; total 22,277, which matches the runtime value recorded in every run summary.

Initialisation is orthogonal [10] with gain $\sqrt{2}$ for the trunk and gain 1.0 for the value head, and gain 0.01 for the policy head so that the initial policy is nearly uniform. The gain $\sqrt{2}$ is the recommendation for ReLU [11], not for $\tanh$; the code contains the expression `math.sqrt(2.0) if nonlinear else math.sqrt(2.0)`, i.e. both branches are identical, so the intended distinction is not realised. Section 16.2 records this as a deviation.

### 7.4 Generalised advantage estimation as implemented

For a rollout of length $T$ with per-environment termination flags,

$$
\delta_t = r_t + \gamma V(o_{t+1})\,(1 - \mathbb{1}^{\text{term}}_t) - V(o_t), \tag{5}
$$

$$
\hat{A}_t = \delta_t + \gamma\lambda\,(1 - \mathbb{1}^{\text{end}}_t)\,\hat{A}_{t+1}, \qquad \hat{R}_t = \hat{A}_t + V(o_t), \tag{6}
$$

where $\mathbb{1}^{\text{end}}_t = \mathbb{1}^{\text{term}}_t \lor \mathbb{1}^{\text{trunc}}_t$ cuts the recursion at every episode boundary, and $V(o_{t+1})$ is replaced by $V(o^{\text{final}}_t)$ when the episode was truncated by the time limit. The two masks differ deliberately: a truncated episode is still bootstrapped (the future exists, it is simply not observed), whereas a terminated episode is not.

Advantages are normalised across the rollout before use:

$$
\tilde{A}_t = \frac{\hat{A}_t - \operatorname{mean}(\hat{A})}{\operatorname{std}(\hat{A}) + 10^{-8}}. \tag{7}
$$

### 7.5 PPO objective

With importance ratio $\rho_t(\theta) = \exp\left(\log \pi_\theta(a_t \mid o_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid o_t)\right)$,

$$
L^{\text{CLIP}} = -\mathbb{E}_t\left[\min\left(\rho_t \tilde{A}_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\tilde{A}_t\right)\right], \tag{8}
$$

$$
L^{V} = \tfrac{1}{2}\,\mathbb{E}_t\left[\left(V_\phi(o_t) - \hat{R}_t\right)^2\right], \tag{9}
$$

$$
L = L^{\text{CLIP}} + c_{vf} L^{V} - \beta\, \mathbb{E}_t\left[\mathcal{H}\left[\pi_\theta(\cdot \mid o_t)\right]\right]. \tag{10}
$$

For the categorical policy the entropy is $\mathcal{H} = -\sum_a \pi_a \log \pi_a$, computed in closed form by the library distribution.

### 7.6 Diagnostics

Two quantities are logged but not optimised. The approximate KL is the low-variance estimator

$$
\widehat{KL}_t = \mathbb{E}_t\left[(\rho_t - 1) - \log \rho_t\right], \tag{11}
$$

and the clip fraction is $\mathbb{E}_t[\mathbb{1}(\lvert \rho_t - 1 \rvert > \epsilon)]$. Early stopping ends the epoch loop when the epoch-mean $\widehat{KL}$ exceeds $1.5\,\tau_{KL} = 0.045$. The critic is monitored with explained variance,

$$
\text{EV} = 1 - \frac{\operatorname{Var}(\hat{R} - V)}{\operatorname{Var}(\hat{R})}, \tag{12}
$$

which is 1 for a perfect critic and 0 for one that predicts the mean.

### 7.7 Optimiser, clipping and schedule

Adam [9] with $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\varepsilon = 10^{-5}$ (the library default is $10^{-8}$; Northstar overrides it). Global gradient-norm clipping is applied before the step:

$$
g \leftarrow g \cdot \min\left(1, \frac{0.5}{\lVert g \rVert_2}\right). \tag{13}
$$

The constant schedule sets $\alpha_t = \alpha$; the optional linear schedule, used only by the first run, is

$$
\alpha_t = \alpha \cdot \max\left(0.05,\ 1 - 0.95\,\frac{k}{K-1}\right) \tag{14}
$$

for iteration $k$ of $K$.

### 7.8 Vehicle kinematics

The car state is $(x, y, \psi, v, \tau, \delta)$ with throttle $\tau \in [-1,1]$ and steering $\delta \in [-1,1]$ (normalised). Actuators approach their commanded targets at a limited rate:

$$
\tau_{t+1} = \tau_t + \operatorname{clamp}\left(\tau^{\text{cmd}} - \tau_t,\ -\kappa_\tau \Delta t',\ \kappa_\tau \Delta t'\right), \qquad \kappa_\tau \in \{4.0,\ 2.5\},
$$

$$
\delta_{t+1} = \delta_t + \operatorname{clamp}\left(\delta^{\text{cmd}} - \delta_t,\ -\kappa_\delta \Delta t',\ \kappa_\delta \Delta t'\right), \qquad \kappa_\delta \in \{2.5,\ 3.5\}, \tag{15}
$$

where $\Delta t' = \Delta t / 4 = 0.025$ s and the smaller rate applies when releasing the throttle or returning the wheel to centre. Longitudinal dynamics are

$$
\dot v = a(\tau) - c_d\, v, \qquad a(\tau) = \begin{cases} 6\tau, & \tau > 0,\\ 10\tau, & \tau < 0,\ v > 0.05,\\ 3.6\tau, & \tau < 0,\ v \le 0.05,\end{cases} \tag{16}
$$

with $v$ clamped to $[-4, 10]$ m/s. Yaw and position follow the kinematic bicycle model [17], [19]:

$$
\dot\psi = \begin{cases} \dfrac{v}{L}\tan(\delta_{\max}\delta), & \lvert v \rvert \ge 0.4,\\ 0, & \text{otherwise},\end{cases} \qquad \dot x = v\cos\psi, \qquad \dot y = v\sin\psi. \tag{17}
$$

With $\delta_{\max} = 0.5$ rad and $L = 2.6$ m the minimum turning radius is $L/\tan(0.5) \approx 4.76$ m. Because $\dot\psi \propto v$, a stationary car cannot rotate in place; this removes the degenerate "spin to farm reward" policy by construction. Integration is semi-implicit Euler at $\Delta t' = 0.025$ s:

$$
\psi \leftarrow \operatorname{wrap}(\psi + \dot\psi\,\Delta t'), \qquad x \leftarrow x + v\cos\psi\,\Delta t', \qquad y \leftarrow y + v\sin\psi\,\Delta t'. \tag{18}
$$

### 7.9 Collision test

Let the car be an oriented box with half-extents $(h_l, h_w)$ and axes $u = (\cos\psi, \sin\psi)$, $w = (-\sin\psi, \cos\psi)$, and let a wall be an axis-aligned box with half-extents $(e_x, e_y)$ centred at $c$. The separating-axis test [18] declares overlap only if, for all four candidate axes $n \in \{(1,0), (0,1), u, w\}$,

$$
\left\lvert (p - c)\cdot n \right\rvert < h_l\lvert u \cdot n \rvert + h_w \lvert w \cdot n \rvert + e_x \lvert n_x \rvert + e_y \lvert n_y \rvert - \xi, \tag{19}
$$

with $\xi = 10^{-9}$ to make contact non-colliding. A broad phase filters walls by circumradius $\sqrt{h_l^2 + h_w^2}$ first.

### 7.10 Range sensing

For ray direction $D$ (unit), segment from $A$ to $A + E$, and $p = O - A$,

$$
t = \frac{(p \times E)}{(D \times E)}, \qquad u = \frac{(p \times D)}{(D \times E)}, \tag{20}
$$

and the hit is valid when $\lvert D \times E \rvert > 10^{-12}$, $0 \le t \le R$, $0 \le u \le 1$. Distances are the minimum valid $t$ per ray and are clamped to $R = 30$ m. All 24 rays are evaluated against all wall segments within the sensor's bounding box in one vectorised operation.

### 7.11 Reward function

Let $d_t = \lVert p_t - g \rVert$ be the distance to the goal, $d^{\star}_t$ the best distance reached so far in the episode, $s_t$ a step counter, and $H$ the horizon. The per-step reward is

$$
\begin{aligned}
r_t =\ & \lambda_p\,(d_{t-1} - d_t) \\
& - c_{\text{step}}\,\mathbb{1}[s_t > 0] \\
& - c_{\text{idle}}\,\mathbb{1}[\lvert v_t \rvert < v_{\text{idle}}] \\
& - c_{\text{stag}}\,\mathbb{1}\left[s_t - s^{\star} \ge 25\right] \\
& + c_{\text{goal}}\,\mathbb{1}[\text{goal}] \\
& - c_{\text{col}}\,\mathbb{1}[\text{collision}] \\
& - c_{\text{to}}\,\mathbb{1}[\text{truncated}],
\end{aligned} \tag{21}
$$

with $\lambda_p = 2.0$, $c_{\text{step}} = 0.01$, $c_{\text{idle}} = 0.02$, $v_{\text{idle}} = 0.8$ m/s, $c_{\text{stag}} = 0.5$, $c_{\text{goal}} = 20$, $c_{\text{col}} = 20$, $c_{\text{to}} = 12$. The stagnation counter resets whenever the distance improves the best-so-far by at least 0.6 m. Summed over an episode of $T$ steps the progress term telescopes:

$$
\lambda_p \sum_{t=1}^{T} (d_{t-1} - d_t) = \lambda_p (d_0 - d_T), \tag{22}
$$

so a successful run on a 40 m map earns at most $2.0 \times 40 + 20 = 100$ before time and idling penalties. The observed final mean reward of +63 on successful-heavy windows is consistent with this bound and with the measured 0.70 success rate.

Two deviations from the source documentation are recorded here because they affect the interpretation of Equation (21). First, the module docstring states that progress rewards are "normalised by distance travelled", which would bound shaping independently of map size; the code implements exactly Equation (22) with no such normalisation, so longer routes earn proportionally more. Second, a `reverse_penalty` field exists in the configuration with a default of 0 and is never read by the reward function, so reversing is free.

### 7.12 Success, efficiency and aggregate metrics

An episode is successful when the goal is reached, and the recorded capacity metrics are

$$
\text{efficiency} = \min\left(1,\ \frac{d_0 - r_g}{\text{path length}}\right), \qquad \text{collision rate} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}[\text{collision}_i]. \tag{23}
$$

Training metrics are computed over a sliding window of the most recent 400 completed episodes (a `deque(maxlen=400)`), and evaluation metrics over all episodes of an evaluation block. Note that success is recorded as `goal_reached` alone, so a step that both reaches the goal and overlaps a wall counts as a success; the variable that would exclude this case is computed but not used for the flag.

### 7.13 Determinism

Seeds are derived, not drawn. For a base seed $b$ and parts $p_1, \dots, p_k$,

$$
\text{seed}(b; p_1,\dots,p_k) = \operatorname{int}_{\text{LE}}\left(\text{BLAKE2b-64}\left(b \Vert p_1 \Vert \cdots \Vert p_k\right)\right) \bmod (2^{31}-1), \tag{24}
$$

which yields disjoint streams for training environments (`derive_seed(seed, "train", i)`), evaluation environments (`eval-env`), evaluation maps (`eval-map`), and the evaluation checker (`eval`). The consequence is that evaluation maps can never coincide with training maps, and a single episode can be regenerated without replaying a run.

## 8. System Architecture

Northstar is organised as a strict dependency chain: configuration has no imports from the simulator, the simulator has no imports from the learner, and the environment is the only layer that knows about both. This makes every layer testable in isolation and is the main architectural claim the project can defend.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Data flow of the implemented system. A 39-dimensional observation is mapped through two 128-unit $\tanh$ layers to a 4-way categorical policy and a scalar value; PPO updates both heads from a 256-step, 4-environment rollout. The action loop is the only feedback path from the network to the simulator; there is no replay buffer, target network or planner.

| Layer | Modules | Responsibility |
|---|---|---|
| Configuration | `config.py` | Typed dataclasses for map, car, observation, reward, environment, PPO, evaluation and training; strict YAML validation that rejects unknown keys; four named difficulty presets |
| Geometry | `sim/geometry.py` | Oriented boxes, separating-axis overlap, broad-phase filtering, wall-segment construction, vectorised ray casting, angle wrapping |
| Physics | `sim/car.py`, `sim/world.py` | Rate-limited actuators, longitudinal dynamics, kinematic bicycle yaw, semi-implicit Euler substeps, collision resolution, 24-ray sensor rig |
| Maps | `sim/mapgen.py` | Scatter, maze and mixed generators; occupancy grid; breadth-first flood fill; start/goal placement with clearance and minimum separation; deterministic retries |
| Environment | `env/actions.py`, `env/observation.py`, `env/rewards.py`, `env/driving_env.py` | Action mapping, observation construction, shaped reward, Gym-like `reset`/`step` API with separate `terminated` and `truncated` flags |
| Learning | `rl/policy.py`, `rl/rollout.py`, `rl/ppo.py`, `rl/vec_env.py` | Actor-critic network, rollout storage and GAE, clipped PPO update, serial and subprocess vectorisation |
| Training | `training/trainer.py`, `training/checkpoint.py` | Main loop, periodic evaluation, checkpoint promotion, resume, interruption handling |
| Evaluation | `eval/evaluator.py` | Fixed-seed evaluation on disjoint map streams, per-difficulty aggregation |
| Instrumentation | `utils/seeding.py`, `utils/metrics.py`, `utils/device.py` | Hash-derived seeds, episode aggregation, device selection |
| Experiment record | `experiments/layout.py`, `recorder.py`, `metadata.py`, `report.py`, `charts.py`, `collectors.py` | Session directories, JSONL events, per-session summary, Markdown report and SVG charts |
| Interfaces | `cli/train.py`, `evaluate.py`, `watch.py`, `dashboard.py`, `benchmark.py`, `report.py` | Six console entry points: `northstar-train`, `northstar-eval`, `northstar-watch`, `northstar-dashboard`, `northstar-benchmark`, `northstar-report` |
| Visualisation | `viz/watch.py`, `render.py`, `dashboard.py` | Live Pygame window, map preview renderer, training dashboard |

The repository ships 140 tests across 17 files (`tests/test_physics.py`, `test_geometry.py`, `test_mapgen.py`, `test_observation.py`, `test_policy_ppo.py`, …) covering the simulator, the environment contract, the learner and the experiment recorder. Tests are part of the reproducibility claim but are not evidence of learning quality.

### 8.1 One interface, two clocks

The environment exposes the Gym convention `reset() -> (obs, info)` and `step(a) -> (obs, reward, terminated, truncated, info)` [14]. The separation of `terminated` and `truncated` is not cosmetic: it drives Equations (5)–(6), and a system that conflated the two would bootstrap value into terminal states. The same interface is shared by the training loop, the evaluator and the live viewer, so all three observe identical dynamics.

## 9. Methodology

The work is an *engineering case study with controlled runs*, not a hypothesis test with a pre-registered design. This is stated plainly because it determines which conclusions are legitimate.

### 9.1 Design

| Aspect | Choice |
|---|---|
| Unit of study | One training session (a run), identified by a run directory and experiment record |
| Manipulated variables | Environment count, vectorisation backend, iteration budget, map difficulty (preset or mix), learning-rate schedule, resume checkpoint |
| Held constant | Network shape (39-128-128-4/1), PPO hyper-parameters, reward coefficients, 64 m x 64 m maps, 600-step horizon, seed 7 |
| Measured variables | Training-window success, collision and time-out rates, mean reward, episode length, completion time, path efficiency, policy/value loss, entropy, approximate KL, clip fraction, gradient norm, explained variance, throughput, wall clock |
| Evaluation | Deterministic action selection on 12 fixed easy and 12 fixed medium maps, identical across runs and checkpoints |
| Replication | One training seed; one three-way replication at two iterations (§14.5) |

### 9.2 Measurement definitions

*Training success* is the fraction of the last 400 completed episodes that reached the goal. It is a *training-stream* statistic: it is measured by the behaviour policy that generated the data, with exploration noise, on freshly sampled maps. *Evaluation success* is the fraction of a fixed evaluation block that reached the goal under deterministic action selection. The two are not interchangeable, and the gap between them (roughly 0.70 training against 0.83–1.00 evaluation late in training) is reported rather than collapsed.

Throughput is session environment steps divided by wall-clock time since the session began, which includes evaluation and checkpoint writes; the per-iteration time excludes the periodic evaluation that follows it. Both are reported because the difference is large (Section 14.4).

### 9.3 Analysis approach

Curves are plotted as rolling means with the window stated in the caption; no smoothing is applied to any number in a table. No confidence intervals are computed for training metrics because the 400-episode window is a correlated time series, not an i.i.d. sample; for evaluation metrics the binomial standard error at $p = 0.7$ and $n = 12$ is $\sqrt{0.7 \cdot 0.3/12} \approx 0.13$, which is larger than most differences discussed in Section 14. This number is the single most important caveat in the paper.

## 10. Learning Algorithms

### 10.1 Implemented algorithm

Algorithm 1 is the loop as executed, with the constants of §10.2.

```
Algorithm 1: Northstar training iteration
given: N = 4 environments, T = 256 rollout steps, M = 512 minibatch, K = 4 epochs
o <- reset all environments
for iteration = 1 .. K_total:
    for t = 1 .. T:
        a_t, log pi_t, V_t <- pi_theta(o_t)            # sample, no grad
        o_{t+1}, r_t, term_t, trunc_t <- step(a_t)
        store(o_t, a_t, log pi_t, V_t, r_t, term_t, trunc_t)
    A_hat, R_hat <- GAE(gamma, lambda, V(o_T), V(o_final | trunc))   # Eqs. 5-6
    A_hat <- normalise(A_hat)                                        # Eq. 7
    for epoch = 1 .. K:
        for each minibatch of size M from the T*N samples:
            L <- L_CLIP + 0.5 * L_V - 0.01 * H                        # Eqs. 8-10
            g <- grad(L); g <- clip_norm(g, 0.5); Adam.step()          # Eq. 13
        if mean KL(epoch) > 1.5 * 0.03: break                          # Eq. 11
    if iteration % 10 == 0: evaluate on 24 fixed maps; promote if better
    if iteration % 20 == 0: write last.pt + snapshot
```

### 10.2 Hyper-parameters

| Parameter | Value | Note |
|---|---|---|
| Hidden layers | 128, 128 | $\tanh$ |
| Learning rate | $3\times10^{-4}$ | Constant in ten of eleven runs; linear decay to 5 % in the first |
| Discount $\gamma$ | 0.99 | 100-step horizon |
| GAE $\lambda$ | 0.95 | 67-step advantage horizon |
| Clip range $\epsilon$ | 0.2 | |
| Value coefficient $c_{vf}$ | 0.5 | |
| Entropy coefficient $\beta$ | 0.01 | 0.006 in the first run only |
| Epochs per iteration | 4 | Early-stopped by KL |
| Minibatch size | 512 | 2 minibatches per epoch at 1,024 samples |
| Gradient-norm clip | 0.5 | Applied before the step |
| Target KL | 0.03 | Stop when epoch mean exceeds 0.045 |
| Advantage normalisation | On | Equation (7) |
| Optimiser | Adam | $\varepsilon = 10^{-5}$ |
| Rollout length | 256 | Per environment |
| Environments | 4 | 8 with the subprocess backend in the first run |
| Samples per iteration | 1,024 | $256 \times 4$ |

### 10.3 What is not implemented

The following are absent from the code and must not be attributed to it: experience replay, target networks, n-step returns other than GAE, recurrent or attention policies, frame stacking, action repeat, intrinsic motivation or curiosity, hindsight relabelling, curriculum learning, population-based training, self-play, evolutionary operators, imitation or pretraining, and any model-based component. The project name and its report template mention "generations", but no generation exists.

## 11. Environment Design

### 11.1 Maps

Maps are 64 m x 64 m with a 0.8 m border. Three generators are implemented and all three are exercised by the difficulty presets (Figure 2, Figure 3).

![Figure 2](figures/fig2_maps.png)

**Figure 2.** Four real maps produced by the evaluation/training configuration, with the car at its start pose and the 24 measured rays drawn in orange. Wall counts are those of the generated maps (border walls included). These four panels correspond to the four presets in §11.3.

![Figure 3](figures/fig2b_generators.png)

**Figure 3.** One rendered map per generator at the stated seeds, with the start pose (blue rectangle) and goal (green circle at the goal radius). From left to right: `scatter` (rejection-sampled rectangles, 16 walls), `mixed` (maze with walls removed plus obstacles, 37 walls) and `maze` (recursive backtracker, 52 walls). Start-goal distances are 65.4 m, 68.4 m and 65.6 m respectively.

| Generator | Construction | Failure mode it tests |
|---|---|---|
| `scatter` | Axis-aligned rectangles rejection-sampled with a 2.5 m inflation margin; up to $60n$ attempts | Local detours; obstacle avoidance at speed |
| `maze` | Recursive backtracker over an $n \times n$ grid; walls emitted as thin rectangles; `open_ratio` removes a fraction of interior walls | Corridor following; sharp turns; long horizons |
| `mixed` | Maze with `open_ratio` ≥ 0.15 plus a reduced scatter set | Loops, plazas and dead ends together |

### 11.2 Solvability and placement

Every candidate map is validated before use. An occupancy grid at 0.5 m resolution is built by inflating walls by $r_{\text{inflate}} = w_{\text{car}}/2 + 0.15 = 1.15$ m, and a 4-connected breadth-first flood fill from the start cell must reach the goal cell. Start placement requires an additional 3.0 m clearance. If no placement satisfies the configured minimum start-goal distance, the code relaxes the constraint by sampling the farthest decile of the reachable set instead of failing.

That fallback has a measurable consequence, and it is not the one the preset design intends. Over 50 seeds per generator:

| Generator | Minimum start-goal distance | Median | Seeds below the 24 m minimum | Median wall count |
|---|---|---|---|---|
| `scatter` (12 obstacles) | 24.4 m | 41.3 m | 0 / 50 | 16 |
| `mixed` (7 cells, 8 obstacles) | 24.5 m | 38.4 m | 0 / 50 | 38 |
| `maze` (9 cells, `open_ratio` 0.05) | 4.7 m | 25.6 m | **21 / 50** | 63 |

In narrow-corridor mazes the reachable free set is small, so the relaxation triggers in 42 % of seeds and produces episodes as short as 4.7 m, while other seeds produce 66 m routes. The maze family therefore varies both *topology* and *task length*, which confounds any difficulty comparison based on it. This is a design issue discovered while writing this paper, not a property that was known during training.

### 11.3 Presets

| Preset | Generator | Obstacles | Maze cells | Open ratio | Min start-goal | Goal radius |
|---|---|---|---|---|---|---|
| easy | scatter | 6 | — | — | 16.0 m | 2.6 m |
| medium | scatter | 14 | — | — | 24.0 m | 2.4 m |
| hard | mixed | 10 | 7 | 0.25 | 28.0 m | 2.2 m |
| extreme | maze | — | 10 | 0.05 | 32.0 m | 2.2 m |

### 11.4 Actions and actuation

Four actions map to actuator targets: forward $(\tau, \delta) = (1, 0)$, backward $(-1, 0)$, left $(0, 1)$, right $(0, -1)$. Because turns command zero throttle, a turn is also a lift-off, and because yaw rate is proportional to speed (Equation 17), a stopped car cannot rotate. The resulting motion is smooth by construction: the action is a target, and rate limits (Equation 15) decide how fast it is approached. The minimum turning radius of 4.76 m at full lock is the dominant geometric constraint in 3–4 m wide corridors.

### 11.5 Episode semantics

| Event | `terminated` | `truncated` | Reward | Bootstrap in GAE |
|---|---|---|---|---|
| Goal reached | True | False | $+20$ (+ progress) | No |
| Collision | True | False | $-20$ (+ partial progress) | No |
| Step limit (600) | False | True | $-12$ | Yes, from $V(o_{T})$ |

### 11.6 Observation and reward summary

| Observation block | Dim | Range |
|---|---|---|
| Pose ($x, y$ normalised, $\sin\psi$, $\cos\psi$) | 4 | $[-1,1]$ |
| Velocity (speed, longitudinal duplicate, lateral constant 0) | 3 | $[-1,1]$ |
| Goal (distance normalised by diagonal, bearing sin/cos) | 3 | $[0,1]$, $[-1,1]$ |
| Collision flag | 1 | $\{0,1\}$ |
| Previous action one-hot | 4 | $\{0,1\}$ |
| Range sensors (24 rays over 220°) | 24 | $[-1,1]$ |
| **Total** | **39** | |

| Reward term | Coefficient | Applied when |
|---|---|---|
| Progress | 2.0 per metre closed | Every step |
| Time | 0.01 | Every step after the first |
| Idle | 0.02 | $\lvert v \rvert < 0.8$ m/s |
| Stagnation | 0.5 | 25 steps without 0.6 m of new best distance |
| Goal | 20.0 | Goal reached |
| Collision | 20.0 | Collision |
| Time-out | 12.0 | Step limit |
| Clip total | 0 (disabled) | — |
| Reverse penalty | 0 (never read) | — |
| Success speed bonus | 0 (disabled) | — |

## 12. Training Methodology

### 12.1 The loop

Each iteration collects $256 \times N$ transitions, computes GAE, performs four epochs of minibatch updates with KL early stopping, appends episode summaries to the 400-episode window, writes one JSONL record, and on schedule evaluates and checkpoints. With $N = 4$ this is 1,024 samples and two minibatches per epoch, i.e. eight optimiser steps per iteration under the default configuration.

### 12.2 Vectorisation

Two backends exist: `serial`, which steps $N$ `DrivingEnv` objects in-process, and `subprocess`, which steps them in worker processes. The long runs use `serial` with $N = 4$, which is the right choice on a four-core machine because the simulator is NumPy-bound and the PPO update itself uses all cores through BLAS. The single 8-environment run used `subprocess` on the 10-core Apple M5 and reached 8,757 steps/s, roughly eight times the later per-run rate, largely because it had twice the environments, no periodic evaluation at 10-iteration intervals, and a different CPU.

### 12.3 Evaluation cadence and checkpoint promotion

Evaluation runs every 10 iterations (and on the final iteration) on 12 easy plus 12 medium maps drawn from the evaluation seed stream. A checkpoint is *promoted* to `best.pt` when it improves on the incumbent, using the strict lexicographic rule

$$
\text{promote} \iff \left( s > s^{\text{best}} + 10^{-9} \right) \ \lor \ \left( \lvert s - s^{\text{best}} \rvert \le 10^{-9} \ \land \ t < t^{\text{best}} - 10^{-9} \right), \tag{25}
$$

where $s$ is evaluation success and $t$ is mean completion time. In words: success first, then speed. Because $t$ only matters when success is exactly equal, the scheme behaves as "reach the highest success seen, then keep the fastest checkpoint that achieved it". Section 14.2 shows this rule selecting version 8 of the long run at 8.075 s mean completion time. Snapshots are written every 20 iterations with a rolling window of five, plus `last.pt`.

### 12.4 Records

Every session writes `metrics.jsonl` (one record per iteration and per evaluation), `events.jsonl`, `session_summary.json`, `evaluation_metrics.csv`, `resource_metrics.csv`, `lineage.json`, a Markdown report and SVG charts into an experiment directory. It is this record, not the console output, that the present paper analyses.

## 13. Experimental Setup

### 13.1 Hardware and software

| Item | Value |
|---|---|
| Training host | Intel Core i5, 4th generation (user-reported), 4 logical cores |
| Memory | 16 GB (user-reported; the experiment records do not capture RAM) |
| Operating system | Linux 7.0.0-44-generic, x86_64 |
| First run host | Apple M5, 10 cores, macOS 27.2.1, 8 subprocess environments |
| Python | 3.14.4 (3.14.3 on the first run) |
| PyTorch [15] | 2.15.0+cpu |
| NumPy [16] | 2.5.5 |
| pygame-ce | 2.5.8 (viewer only) |
| Accelerator | None. CUDA unavailable; MPS available on the macOS run but not selected (`device: cpu`) |
| Torch threads | 4 |

The absence of a GPU is a design constraint, not an accident: 22,277 parameters are small enough that CPU inference dominates the step, and the bottleneck is the simulator rather than the network.

### 13.2 Runs

Twelve sessions are listed below; eleven have a summary and an experiment report, and `nex_run` has metrics only. The 89.8 h total covers the eleven summarised sessions. Wall-clock times are as reported by each session; step counts for resumed runs are cumulative from the checkpoint they resumed, with the per-session increment shown in parentheses.

| Run | Record | Iterations | Environment steps | Wall clock | Envs / backend | Best eval success | Final training success |
|---|---|---|---|---|---|---|---|
| `nex_2iter` | exp_004 | 2 | 2,048 | 30.3 s | 4 / serial | 0.021 | 0.000 |
| `nex_2iter-1` | exp_005 | 2 | 2,048 | 31.0 s | 4 / serial | 0.021 | 0.000 |
| `nex_2iter-2` | exp_006 | 2 | 2,048 | 30.5 s | 4 / serial | 0.021 | 0.000 |
| `nex_run` | none | 33 | 33,792 | — | 4 / serial | 0.021 | 0.0095 |
| `nex_run-1` | exp_003 | 400 | 409,600 | 564.1 s | 4 / serial | 0.250 | 0.028 |
| `nex_4env` | exp_009 | 54 | 55,296 | 91.0 s | 4 / serial | 0.000 | 0.0085 |
| `nex_4d` | exp_007 | 315 | 322,560 | 424.6 s | 4 / serial | 0.167 | 0.0125 |
| `nex_4d-1` | exp_008 | 80,596 | 82,530,304 | 22.4 h | 4 / serial | 1.000 | 0.6875 |
| `nex_4env_from_best` | exp_010 | 63,225 (165 new) | 64,742,400 (168,960 new) | 145.9 s | 4 / serial | 1.000 (inherited) | 0.6425 |
| `nex_4env_from_best_tmux` | exp_011 | 63,420 (195 new) | 64,942,080 (199,680 new) | 172.6 s | 4 / serial | 1.000 (inherited) | 0.7150 |
| `nex_4env_66h` | exp_012 | 324,054 (260,634 new) | 331,831,296 (267,088,896 new) | 66.9 h | 4 / serial | 1.000 | 0.6975 |
| macOS smoke run | exp_001 | 150 | 307,200 | 39.7 s | 8 / subprocess | 0.120 | 0.065 |

Two conventions matter when reading this table. First, resumed runs continue the iteration counter, so `nex_4env_66h` *starts* at iteration 63,226 rather than 1. Second, the step counter inside a resumed checkpoint lags the true cumulative total by the previous session's increments, so the three resumed runs double-count 168,960 + 199,680 steps; summed run headers give 545.1 M steps, while the actual number of distinct environment steps is approximately 332.9 M.

The lineage is: a fresh run (`nex_4d-1`) to iteration 80,596; two short fine-tuning attempts from its best checkpoint (`nex_4env_from_best`, `nex_4env_from_best_tmux`); and the long continuation (`nex_4env_66h`) resumed from the *last* checkpoint of the first fine-tuning attempt. The long run is therefore not a continuation of the 22.4 h run's weights at 80 k iterations, but of a 63 k-iteration checkpoint that had passed through two short fine-tuning sessions.

### 13.3 Evaluation protocol

The evaluation seed is `derive_seed(7, "eval") = 428,045,383`. For each difficulty $k$ and episode index $i$, the environment seed is `derive_seed(428045383, "eval-env", k, i)` and the map seed is `derive_seed(428045383, "eval-map", k, i)`, so every checkpoint in every run is scored on exactly the same 24 maps. Actions are the argmax of the policy logits. This makes checkpoints comparable to each other but means the evaluation measures performance on a *fixed sample*, with a standard error of about 0.13 at $p=0.7$, $n=12$ per difficulty.

## 14. Results and Performance Evaluation

All numbers in this section are read from the recorded metrics, not re-estimated. Curves are 30–40 record rolling means; tables report measured values at the stated iterations.

### 14.1 Learning dynamics

![Figure 4](figures/fig3_learning_curves.png)

**Figure 4.** Training-stream behaviour across the two long sessions. Left: success rate of the last 400 episodes, rolling mean. The dotted line at iteration 63,226 is where the second session resumed. Centre: mean episode reward. Right: collision and time-out rates (solid: resumed run, dashed: fresh run). Learning is fast for the first ~25 k iterations and then plateaus.

**Fresh run (`nex_4d-1`, 0–80,596 iterations, 22.4 h).** The decile samples show the shape of learning without smoothing:

| Iteration | Success | Mean reward | Collision | Time-out |
|---|---|---|---|---|
| 1 | 0.000 | −24.6 | 0.83 | 0.11 |
| 8,059 | 0.295 | 25.0 | 0.67 | 0.03 |
| 16,118 | 0.428 | 35.6 | 0.55 | 0.02 |
| 24,177 | 0.570 | 47.6 | 0.41 | 0.02 |
| 32,236 | 0.658 | 58.7 | 0.33 | 0.01 |
| 40,295 | 0.605 | 53.6 | 0.38 | 0.01 |
| 48,354 | 0.680 | 62.2 | 0.31 | 0.01 |
| 56,413 | 0.645 | 57.3 | 0.34 | 0.01 |
| 64,472 | 0.680 | 62.1 | 0.31 | 0.005 |
| 72,531 | 0.678 | 61.8 | 0.32 | 0.005 |
| 80,590 | 0.690 | 62.6 | 0.30 | 0.005 |

Eighty percent of the eventual performance is reached by iteration ~25,000 (about 7 hours), and the remaining 55,000 iterations add roughly 0.03 success and improve completion time. This is the classic PPO profile on a shaped navigation task: fast initial progress, then a long tail dominated by collision avoidance.

**Resumed run (`nex_4env_66h`, 63,226–324,054 iterations, 66.9 h).** Because it resumed from a partially trained checkpoint, the first recorded window is already strong (0.80) and then *drops*, because the resumed weights are re-optimised against a different environment RNG state:

| Iteration | Window reward | Success | Entropy | Explained variance | Approx. KL | Clip fraction |
|---|---|---|---|---|---|---|
| 63,226 | 74.2 | 0.800 | 0.367 | 0.868 | 0.00111 | 0.0112 |
| 80,000 | 57.5 | 0.640 | 0.327 | 0.847 | 0.00122 | 0.0127 |
| 100,000 | 58.5 | 0.640 | 0.339 | 0.659 | 0.00116 | 0.0100 |
| 120,000 | 61.0 | 0.698 | 0.347 | 0.718 | 0.00318 | 0.0171 |
| 140,000 | 53.9 | 0.590 | 0.331 | 0.739 | 0.00063 | 0.0059 |
| 160,000 | 59.7 | 0.670 | 0.278 | 0.773 | 0.00136 | 0.0105 |
| 180,000 | 62.3 | 0.688 | 0.319 | 0.671 | 0.00134 | 0.0137 |
| 200,000 | 62.1 | 0.695 | 0.286 | 0.775 | 0.00051 | 0.0042 |
| 220,000 | 67.3 | 0.750 | 0.317 | 0.876 | 0.00214 | 0.0232 |
| 240,000 | 61.6 | 0.698 | 0.331 | 0.835 | 0.00072 | 0.0066 |
| 260,000 | 60.2 | 0.675 | 0.342 | 0.754 | 0.00089 | 0.0088 |
| 280,000 | 66.1 | 0.748 | 0.358 | 0.667 | 0.00651 | 0.0220 |
| 300,000 | 65.8 | 0.743 | 0.301 | 0.954 | 0.00078 | 0.0095 |
| 320,000 | 60.0 | 0.663 | 0.307 | 0.829 | 0.00413 | 0.0266 |
| 324,054 | 63.0 | 0.698 | 0.291 | 0.945 | 0.00320 | 0.0320 |

There is no trend in this table. The success column oscillates between 0.59 and 0.80 with no drift; a linear fit over the 260 k iterations is indistinguishable from zero slope. The final training window is reward +62.95, success 0.698, collision 0.300, time-out 0.0025, mean episode length 97.7 steps (9.8 s), mean path length 43.8 m, efficiency 0.72, with 4.48 m/s mean speed over successful episodes.

![Figure 5](figures/fig4_eval_trajectory.png)

**Figure 5.** Periodic evaluation during the long run. Left: every evaluation (grey points) and a 200-evaluation rolling mean (blue); the estimator rarely returns the same value twice. Right: per-difficulty success, showing that the easy set saturates while the medium set supplies most of the variance.

### 14.2 Evaluation behaviour and checkpoint selection

| Iteration | Easy | Medium | Aggregate | Comment |
|---|---|---|---|---|
| 63,230 | 1.000 | 0.750 | 0.875 | first evaluation after resume |
| 79,660 | 1.000 | 1.000 | 1.000 | first perfect block; promoted (v1) |
| 100,000 | 1.000 | 0.750 | 0.875 | |
| 150,000 | 0.917 | 0.833 | 0.875 | |
| 200,000 | 0.917 | 0.750 | 0.833 | |
| 250,000 | 0.917 | 1.000 | 0.958 | |
| 260,000 | 1.000 | 1.000 | 1.000 | promoted (v3) |
| 300,000 | 0.917 | 0.833 | 0.875 | |
| 307,690 | 1.000 | 1.000 | 1.000 | **final best checkpoint (v8)**, 8.075 s mean time |
| 320,000 | 0.917 | 0.750 | 0.833 | |
| 324,050 | 1.000 | 0.917 | 0.958 | final weights, 8.3 s / 9.4 s mean time |

The promoted checkpoint at iteration 307,690 solved all 24 evaluation episodes with a mean completion time of 8.075 s and mean path efficiency 0.815. The weights saved 6,360 iterations later solved 23 of 24. Both facts are true, and together they are the most important result in the paper: performance at this level of training is a *distribution*, not a point, and the checkpoint that looks perfect was selected because it lies in the upper tail.

| Iterations | Evaluations | Blocks scoring 1.000 | Share |
|---|---|---|---|
| 50,000–100,000 | 3,677 | 16 | 0.4 % |
| 100,000–150,000 | 5,000 | 60 | 1.2 % |
| 150,000–200,000 | 5,000 | 38 | 0.8 % |
| 200,000–250,000 | 5,000 | 128 | 2.6 % |
| 250,000–300,000 | 5,000 | 250 | 5.0 % |
| 300,000–324,054 | 2,406 | 83 | 3.4 % |
| **Total** | **26,083** | **575** | **2.2 %** |

The share of perfect blocks rises slowly and then stops rising, which is consistent with the flat training curve: the policy is not getting better on average, but the tail of its evaluation distribution is thickening slightly. Evaluation blocks are not independent (they occur every ten iterations on the same 24 maps), so this table describes the estimator's behaviour, not a learning trend.

### 14.3 Difficulty coverage

The periodic evaluation covers easy and medium by configuration. Hard and extreme appear only in the `final_eval` block, which never executed on the long runs because they were interrupted. The only four-difficulty record in the archive is the first run, after 150 iterations, i.e. a policy that had learned essentially nothing:

| Difficulty | Episodes | Success | Collision | Time-out | Mean time |
|---|---|---|---|---|---|
| easy | 25 | 0.32 | 0.40 | 0.28 | 26.0 s |
| medium | 25 | 0.04 | 0.72 | 0.24 | 17.3 s |
| hard | 25 | 0.00 | 0.40 | 0.60 | 37.0 s |
| extreme | 25 | 0.12 | 0.16 | 0.72 | 43.8 s |

The extreme result (0.12) is higher than hard (0.00) for a policy that cannot navigate, which is explained by the maze placement behaviour of Section 11.2: some maze maps place the goal a few metres from the start, so a random walk occasionally stumbles into it. This table should not be read as evidence about the trained policy's ability on hard or extreme maps; it is evidence that the four-difficulty protocol exists and that the task is hard for an untrained agent.

### 14.4 Computational performance

| Run | Steps/s (session) | Iteration time | Wall clock | Steps |
|---|---|---|---|---|
| macOS smoke (8 subprocess envs) | 8,757 | — | 39.7 s | 307,200 |
| `nex_run-1` | 748 | — | 564.1 s | 409,600 |
| `nex_4d` | 760 | 0.597 s | 424.6 s | 322,560 |
| `nex_4d-1` | 1,023 | — | 22.4 h | 82,530,304 |
| `nex_4env_from_best` | 1,158 | 0.614 s | 145.9 s | 64,742,400 (cumulative) |
| `nex_4env_from_best_tmux` | 1,157 | 0.694 s | 172.6 s | 64,942,080 (cumulative) |
| `nex_4env_66h` | 1,109 | 0.685 s | 66.9 h | 331,831,296 (cumulative) |

Session throughput and per-iteration rate differ by about 26 %: at 1,024 steps per iteration and 0.685 s per iteration the loop alone sustains 1,495 steps/s, while the session average is 1,109 steps/s. The gap is the periodic evaluation (24 episodes every ten iterations, roughly 626,000 evaluation episodes in total) plus checkpoint writes. Evaluation is therefore a first-order compute cost in this configuration, a fact that is invisible in the reported training throughput.

![Figure 6](figures/fig7_compute.png)

**Figure 6.** Left: session throughput over training, showing a mild decline as episodes lengthen and evaluation blocks accumulate. Right: wall-clock scaling across runs; the four-core CPU sustains a roughly constant step rate from 10³ to 10⁸ steps.

### 14.5 Determinism and reproducibility

Three runs of two iterations each, launched independently with the same configuration and seed, produced identical metrics:

| Quantity | `nex_2iter` | `nex_2iter-1` | `nex_2iter-2` |
|---|---|---|---|
| Mean episode reward | −17.89072 | −17.89072 | −17.89072 |
| Success / collision / time-out | 0.0 / 1.0 / 0.0 | 0.0 / 1.0 / 0.0 | 0.0 / 1.0 / 0.0 |
| Episodes in window | 14 | 14 | 14 |
| Entropy | 1.38435 | 1.38435 | 1.38435 |
| Value loss | 13.76832 | 13.76832 | 13.76832 |
| Gradient norm | 2.89896 | 2.89896 | 2.89896 |
| Evaluation success (48 episodes) | 0.020833 | 0.020833 | 0.020833 |
| Evaluation mean time | 46.7604 s | 46.7604 s | 46.7604 s |
| Wall clock | 30.3 s | 31.0 s | 30.5 s |
| Checkpoint SHA-256 | distinct | distinct | distinct |

Bit-level agreement across sessions, with only timestamps, wall clock and serialised checkpoint bytes differing, is a stronger reproducibility statement than most RL papers provide, and it is a property of the engineering (derived seeds, per-environment generators, deterministic stepping) rather than of the algorithm.

### 14.6 Fine-tuning a converged policy

The two short runs that resumed from a perfect-evaluation checkpoint are the clearest failure case in the archive.

![Figure 7](figures/fig6_finetune.png)

**Figure 7.** Training success immediately after resuming from `best.pt` (evaluation success 1.000) with a constant learning rate of $3\times10^{-4}$. The policy is transiently destroyed and only partially recovers within the 165–195 iterations that were run.

Run C drops to 0.50 in its first window and recovers to about 0.70 by iteration 48 before decaying to 0.64 at 165; run D drops from 0.80 to 0.68 and recovers to 0.725 at 195. Neither run had time to converge. The mechanism is visible in the diagnostics: with PPO's trust region reset (the ratio is 1 at resume), a constant learning rate applies full-size updates to weights that were previously being refined by much smaller effective steps, and the value function must be relearned against a changed data distribution. This is a known behaviour of on-policy fine-tuning, and it is reported here because it is the kind of result that is normally omitted.

### 14.7 Optimisation diagnostics

![Figure 8](figures/fig5_diagnostics.png)

**Figure 8.** Optimisation diagnostics over the long run. Entropy declines and then stabilises; the critic is well calibrated throughout (explained variance 0.66–0.95); approximate KL stays two orders of magnitude below the 0.045 early-stopping threshold; clip fraction rises with the KL spikes.

Three observations matter for interpretation. First, the policy entropy falls from 1.386 nats (uniform) to about 0.29, i.e. the categorical distribution becomes strongly peaked; the entropy bonus of 0.01 was insufficient to prevent collapse, and the plateau in success coincides with the plateau in entropy. Second, the approximate KL never approaches the early-stopping threshold (maximum epoch mean around 0.0065 against 0.045), so the KL guard never fired in the long run; the effective constraint on the step size is the global gradient-norm clip. Third, the pre-clip gradient norm reaches 22.6 at the end, i.e. 45 times the clipping threshold of 0.5, so nearly every update is rescaled by the same factor. The optimiser is therefore not really Adam at a fixed learning rate but Adam with a normalised step of magnitude $\approx 0.5$ in parameter-space norm.

### 14.8 What these results do not establish

| Claim that cannot be made | Reason |
|---|---|
| "The agent generalises to new maps" | Evaluation uses 24 fixed maps; no held-out map family, no difficulty transfer after training |
| "The agent solves the task" | Only easy and medium (12 episodes each); hard and extreme unevaluated after training |
| "Training improves steadily" | No trend over the last 260 k iterations |
| "The best checkpoint is robust" | 1.000 at iteration 307,690 against 0.958 at 324,050; 2.2 % of blocks are perfect |
| "PPO configuration X is better than Y" | No ablation of any hyper-parameter or reward term |
| "The method is competitive" | No baseline comparison (random, heuristic, evolution strategy, DQN) |
| "Results are statistically significant" | One training seed; binomial SE ≈ 0.13 per 12-episode cell |

## 15. Discussion

### 15.1 What is genuinely interesting here

It is not the network. A 39-128-128-4/1 MLP trained with PPO is the least remarkable part of the system. Three engineering properties are, however, worth attention.

**The evaluation stream is provably disjoint from training.** Seeds are derived by hashing a base seed with a stream label (Equation 24), so evaluation maps cannot be training maps, and any single episode can be regenerated from its identifiers. This sounds trivial and is frequently violated in practice.

**Every reward term is observable.** The reward function returns a dictionary of components, which are summed per episode and logged. In this paper that made it possible to establish, without re-running anything, that the progress term is unbounded in map size and that reversing is free, two facts that would otherwise require reading the source.

**The record survives the process.** Sessions write JSONL, a summary, a lineage file and a generated report, and the analysis in this paper was written entirely from those records, without touching the training machine. This is a reproducibility property that most small projects lack.

### 15.2 Contributions, stated conservatively

| # | Contribution | Status |
|---|---|---|
| C1 | A deterministic, CPU-trainable testbed for discrete navigation with procedural maps and a validated solvability check | Engineering |
| C2 | An auditable experiment record including reward decomposition and per-term diagnostics | Engineering |
| C3 | A disjoint hash-derived evaluation protocol with checkpoint comparability across runs | Engineering |
| C4 | An empirical characterisation of where this configuration plateaus (≈0.70 training success, ≈0.30 collision) | Empirical |
| C5 | A documented list of implementation–documentation deviations and their consequences | Methodological |
| — | A new learning algorithm, architecture or training method | **None** |

### 15.3 Why the agent still collides

At the end of training, 30.0 % of episodes end in collision and 0.25 % in a time-out. The failure mode is sharply defined: the agent drives quickly and hits walls. Three mechanisms in the design make this the expected outcome.

First, the reward is *price-linear and clearance-blind*. Closing one metre earns $+2$; a collision costs 20, which equals exactly ten metres of progress. On a 40 m map, a shortcut that saves more than ten metres of detour is worth taking in expectation even if it fails every time it is attempted with probability one. Nothing in the shaping distinguishes a 0.5 m gap from a 3 m gap.

Second, the observation compresses free space into 24 rays with a 30 m range, so the geometry that matters for a 4.4 m × 2.0 m car with a 4.76 m minimum turning radius is a small part of the input. A ray fan sampled every 9.6° cannot represent a corner at the resolution the controller would need, and the network has 128 units in which to encode it.

Third, the physics is unforgiving in the correct way: a collision reverts the substep and stops the car dead, and the episode ends. There is no partial credit for grazing a wall, and therefore no gradient signal that distinguishes a near miss from a crash until the crash occurs. A reward that scaled the collision penalty with impact speed, or a shaping term for minimum clearance, would address this directly; neither is implemented.

### 15.4 Why the long run did not improve

The 66.9-hour session added 260,634 iterations and moved training success from 0.640 to 0.698 while the last 60 hours show no trend. Four candidate explanations are consistent with the record, and the record cannot separate them:

1. **Entropy collapse.** Policy entropy falls from 1.386 to 0.29 nats and stops moving; with $\beta = 0.01$ the exploration term is too weak to counteract the advantage signal once collisions dominate the tail.
2. **Optimiser step dominated by clipping.** With pre-clip gradient norms 20–54 against a threshold of 0.5, every update is rescaled to the same norm; the learning rate then acts as a step-size cap, and the KL guard never fires.
3. **Reward ceiling.** The theoretical maximum for a perfect 40 m run is about +100; the observed mean of +63 on a 70 % success stream is close to what the shaping permits. Further improvement would have to come from converting collisions into slow successes, which the reward prices at only ten metres of progress.
4. **Evaluation-limited credit assignment.** The periodic evaluation uses 24 episodes on ten-iteration cadence, and the promotion rule accepts any strict improvement, so a policy that improves by less than one episode per block is invisible to the selection mechanism.

### 15.5 The perfect score is an estimator artefact

The headline result, 24/24 on the fixed evaluation set, must be read with the estimator in mind. Success on a 12-episode block is quantised to steps of $1/12 = 0.083$, and the binomial standard error at $p = 0.9$ and $n = 12$ is 0.087. A policy whose true success rate is 0.90 therefore produces a perfect block roughly 28 % of the time. The observed 2.2 % rate of perfect blocks over the whole run is far below that, which indicates that the *average* policy late in training is around 0.87–0.92 on this set, with occasional blocks at 1.0.

This does not make the 1.0 meaningless: it is a real property of a real checkpoint on real maps, and it is reproducible because the maps are fixed. It does mean that quoting 1.0 as the system's success rate would be a misuse of a single draw.

### 15.6 Comparison with established approaches

No baseline was run, so the only defensible comparison is order-of-magnitude. PPO on low-dimensional control tasks typically needs $10^{7}$–$10^{8}$ environment steps to converge [5], [32]; Northstar used $8.3\times10^{7}$ steps to reach 0.69 and $3.3\times10^{8}$ to reach the same 0.70 with a better completion time. That is consistent with the literature and unremarkable in either direction. Claims of efficiency relative to DQN [7], evolution strategies [27], or model-based control [19] would require running those methods on this environment, which was not done.

The most informative comparison that *can* be made from the archive is internal: the fresh run reached 0.69 in 22.4 h, and the 66.9 h continuation did not exceed it on the training stream. In this configuration, additional optimisation time was not the binding constraint.

### 15.7 Would an evolutionary method have done better?

This is the question the project's framing invites, and it cannot be answered from the present work because no evolutionary method was implemented. What can be said is what a fair comparison would require: identical observation and action interfaces, identical map streams, a fixed evaluation budget, a parameter-noise or population-based ES with the same 22,277 parameters, and at least five seeds per method. Evolution strategies are competitive with policy gradients on small control problems precisely where gradients are noisy [27], [28], and this environment's discrete action space with sparse terminal reward is a plausible candidate. Until that experiment exists, the honest statement is that Northstar is a PPO system and makes no claim about evolutionary alternatives.

## 16. Limitations

### 16.1 Experimental limitations

| Limitation | Consequence |
|---|---|
| One training seed | Every learning curve is a single realisation; seed variance is unmeasured |
| 24 evaluation episodes | Per-difficulty SE ≈ 0.13 at $p=0.7$; differences under ~2 episodes are noise |
| Fixed evaluation maps | Measures improvement on a sample, not generalisation to new maps |
| Hard/extreme not evaluated after training | The system's competence on two of four presets is unknown |
| No ablations | No statement can be made about which component matters |
| No baselines | No comparative claim of any kind |
| No statistical tests | No confidence intervals, no bootstrap, no significance |
| Evaluation cost not separated in logs | Training throughput understates loop throughput by ~26 % |
| Energy and temperature not measured | No efficiency claim beyond wall clock |

### 16.2 Implementation deviations from documentation

These are recorded because they change how the system should be interpreted. Each was verified in the source during the preparation of this paper.

| # | Deviation | Location | Effect |
|---|---|---|---|
| D1 | Lateral-velocity feature is a constant 0 | `env/observation.py` | One of 39 inputs carries no information |
| D2 | Longitudinal-velocity feature duplicates speed | `env/observation.py` | A second input is redundant |
| D3 | `reverse_penalty` is never read by the reward | `env/rewards.py`, `config.py` | Reversing is free despite the option existing |
| D4 | Progress reward is not normalised, contrary to the module docstring | `env/rewards.py` | Shaping scales with route length, so long maps pay more |
| D5 | Success flag ignores simultaneous collision | `env/driving_env.py` | A goal-contact crash counts as success |
| D6 | Initialisation gain is $\sqrt{2}$ in both activation branches | `rl/policy.py` | Larger initial activations than intended for $\tanh$ |
| D7 | `clip_total` and `success_speed_bonus` default to 0 and are inactive | `config.py` | Documented options that do nothing unless set |
| D8 | `minibatches` argument of `RolloutBuffer.tensors` is unused | `rl/rollout.py` | Dead parameter |
| D9 | Maze start-goal relaxation triggers in 42 % of seeds | `sim/mapgen.py` | Maze difficulty conflates topology and route length |
| D10 | Reports print the learning rate as `0` in some tables | `experiments/report.py` | Display-only; the run used $3\times10^{-4}$ |

### 16.3 Artifact limitations

The archived copy analysed for this paper contains no model weights: every `checkpoints/versions/` directory is empty, and neither `best.pt` nor `last.pt` is present. The generated SVG charts and the CSV exports referenced by each report are also absent. One run (`nex_run`) has metrics but no summary, and `experiment_002` does not exist in the archive. The reports of interrupted runs show "final evaluation success rate —", which is correct behaviour but makes them look incomplete at a glance. Any re-evaluation of the trained policy, including the hard/extreme test recommended in Section 17, requires the original checkpoint from the training machine.

### 16.4 Scope limitations

The simulator is 2D and kinematic: no tyre slip, no suspension, no sensor noise, no moving obstacles, no other agents, no perception from pixels. The action space is four discrete commands rather than continuous steering and throttle. Generalisation is within a fixed map family. None of these limitations is hidden in the results, but together they bound what the system can be used to study: it is a navigation-learning testbed, not a driving simulator.

## 17. Future Research Directions

Each item states the experiment that would settle it, not only the idea.

1. **Multi-seed replication.** Train 10 seeds for 30 k iterations each and report stratified bootstrap confidence intervals on the success curve [35]. Expected cost at the measured rate: ~2.5 h per seed.
2. **Four-difficulty evaluation of the final policy.** Load `best.pt` and evaluate 100 episodes per preset. This is the single cheapest experiment that would materially change the paper's claims.
3. **Reward ablation.** Four runs with progress scale $\{1, 2, 4\}$, collision penalty $\{10, 20, 40\}$, and a speed-scaled collision penalty; measure collision rate at matched success. This tests the Section 15.3 argument directly.
4. **Observation ablation.** Remove the degenerate features (D1, D2), reduce rays to 12, and add a clearance feature; compare sample efficiency at 10 k iterations.
5. **Baselines on identical maps.** Random policy, greedy goal-seeking with obstacle repulsion, tabular or DQN baseline, and an ES/ARS baseline [27], [28] on the same parameter count and evaluation budget.
6. **Distribution shift.** Train on easy only, evaluate on medium/hard/extreme without fine-tuning, to measure transfer rather than within-preset accuracy. Randomising the map distribution, as in [38], is the natural extension if transfer fails.
7. **Evaluation budget study.** Determine how many episodes are needed to rank checkpoints reliably, and replace the promote-on-any-improvement rule with a significance-aware rule.
8. **Fix the maze placement confound (D9).** Enforce a minimum start-goal distance or report route length as a covariate; re-measure the extreme preset.
9. **Recurrent or frame-stacked policy.** Test whether memory resolves the partial observability of the 220° field of view.
10. **Throughput engineering.** Separate evaluation from the training loop, vectorise the simulator, and measure the effect on wall clock at fixed sample count.
11. **Release weights and an evaluation harness.** Without these, none of the above is reproducible by a third party; this is a prerequisite, not a direction.
12. **Potential-based shaping.** Replace ad-hoc progress shaping with a potential function over distance-to-goal [29] and measure whether the collision rate changes at fixed return.

## 18. Conclusion

Northstar is a small, complete, auditable reinforcement-learning system: a kinematic car, procedural maps with a solvability guarantee, a 39-dimensional observation, a 22,277-parameter actor-critic, and PPO with GAE, all trained on a four-core i5 CPU with 16 GB of RAM over approximately 90 hours of wall clock.

The system learns. Training success rose from 0.00 to 0.70 and mean completion time of successful episodes fell to 9.8 s within the first 22.4 hours; a promoted checkpoint solved all 24 fixed evaluation episodes. The system then stops learning: over the final 60 hours the training stream shows no trend, entropy collapses to 0.29 nats, and the residual failure is almost entirely collisions (30.0 %) rather than time-outs (0.25 %). The perfect evaluation score is a 2.2 % tail event of a noisy 24-episode estimator, not a stable plateau, and the hard and extreme map presets were never evaluated after training.

None of the algorithms is new. The contribution is the record: a system whose every equation, constant and deviation is inspectable, whose evaluation stream is provably disjoint from training, and whose failures are documented with the same care as its successes. On the evidence presented here, the most useful next step is not a longer run. It is a small number of well-chosen experiments, five seeds, four difficulties, and a baseline, on the weights that already exist.

## References

[1] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. Cambridge, MA: MIT Press, 2018.

[2] R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning," *Machine Learning*, vol. 8, nos. 3–4, pp. 229–256, 1992, doi: 10.1007/BF00992696.

[3] V. R. Konda and J. N. Tsitsiklis, "Actor-critic algorithms," in *Advances in Neural Information Processing Systems 12*, 2000, pp. 1008–1014.

[4] J. Schulman, S. Levine, P. Abbeel, M. Jordan, and P. Moritz, "Trust region policy optimization," in *Proc. International Conference on Machine Learning (ICML)*, 2015, pp. 1889–1897, arXiv:1502.05477.

[5] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.

[6] J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "High-dimensional continuous control using generalized advantage estimation," in *Proc. International Conference on Learning Representations (ICLR)*, 2016, arXiv:1506.02438.

[7] V. Mnih *et al.*, "Human-level control through deep reinforcement learning," *Nature*, vol. 518, pp. 529–533, 2015, doi: 10.1038/nature14236.

[8] V. Mnih *et al.*, "Asynchronous methods for deep reinforcement learning," in *Proc. ICML*, 2016, pp. 1928–1937.

[9] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. ICLR*, 2015, arXiv:1412.6980.

[10] X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," in *Proc. International Conference on Artificial Intelligence and Statistics (AISTATS)*, 2010, pp. 249–256.

[11] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in *Proc. IEEE International Conference on Computer Vision (ICCV)*, 2015, pp. 1026–1034, arXiv:1502.01852.

[12] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," *Nature*, vol. 521, pp. 436–444, 2015, doi: 10.1038/nature14539.

[13] I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA: MIT Press, 2016.

[14] G. Brockman *et al.*, "OpenAI Gym," arXiv:1606.01540, 2016.

[15] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems 32*, 2019, pp. 8024–8035.

[16] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020, doi: 10.1038/s41586-020-2649-2.

[17] R. Rajamani, *Vehicle Dynamics and Control*. New York: Springer, 2006.

[18] C. Ericson, *Real-Time Collision Detection*. San Francisco, CA: Morgan Kaufmann, 2005.

[19] J. Kong, M. Pfeiffer, G. Schildbach, and F. Borrelli, "Kinematic and dynamic vehicle models for autonomous driving control design," in *Proc. IEEE Intelligent Vehicles Symposium (IV)*, 2015, pp. 1094–1099, doi: 10.1109/IVS.2015.7225830.

[20] D. A. Pomerleau, "ALVINN: An autonomous land vehicle in a neural network," in *Advances in Neural Information Processing Systems 1*, 1989, pp. 305–313.

[21] M. Bojarski *et al.*, "End to end learning for self-driving cars," arXiv:1604.07316, 2016.

[22] A. Dosovitskiy, G. Ros, F. Codevilla, A. López, and V. Koltun, "CARLA: An open urban driving simulator," in *Proc. Conference on Robot Learning (CoRL)*, 2017, pp. 1–16, arXiv:1711.03938.

[23] J. H. Holland, *Adaptation in Natural and Artificial Systems*. Ann Arbor, MI: University of Michigan Press, 1975.

[24] D. E. Goldberg, *Genetic Algorithms in Search, Optimization, and Machine Learning*. Reading, MA: Addison-Wesley, 1989.

[25] K. O. Stanley and R. Miikkulainen, "Evolving neural networks through augmenting topologies," *Evolutionary Computation*, vol. 10, no. 2, pp. 99–127, 2002, doi: 10.1162/106365602320169811.

[26] J. Lehman and K. O. Stanley, "Abandoning objectives: Evolution through the search for novelty alone," *Evolutionary Computation*, vol. 19, no. 2, pp. 189–223, 2011, doi: 10.1162/EVCO_a_00025.

[27] T. Salimans, J. Ho, X. Chen, S. Sidor, and I. Sutskever, "Evolution strategies as a scalable alternative to reinforcement learning," arXiv:1703.03864, 2017.

[28] F. P. Such, V. Madhavan, E. Conti, J. Lehman, K. O. Stanley, and J. Clune, "Deep neuroevolution: Genetic algorithms are a competitive alternative for training deep neural networks for reinforcement learning," arXiv:1712.06567, 2017.

[29] A. Y. Ng, D. Harada, and S. Russell, "Policy invariance under reward transformations: Theory and application to reward shaping," in *Proc. ICML*, 1999, pp. 278–287.

[30] P. Henderson *et al.*, "Deep reinforcement learning that matters," in *Proc. AAAI Conference on Artificial Intelligence*, 2018, pp. 3207–3214, doi: 10.1609/aaai.v32i1.11694.

[31] L. Engstrom, A. Ilyas, S. Santurkar, D. Tsipras, F. Janoos, L. Rudolph, and A. Madry, "Implementation matters in deep policy gradients: A case study on PPO and TRPO," in *Proc. ICLR*, 2020, arXiv:2005.12729.

[32] M. Andrychowicz *et al.*, "What matters in on-policy reinforcement learning? A large-scale empirical study," in *Proc. ICLR*, 2021, arXiv:2006.05990.

[33] K. Cobbe, C. Hesse, J. Hilton, and J. Schulman, "Leveraging procedural generation to benchmark reinforcement learning," in *Proc. ICML*, 2020, pp. 2048–2056, arXiv:1912.01588.

[34] A. Zhang, N. Ballas, and J. Pineau, "A study on overfitting in deep reinforcement learning," arXiv:1804.06893, 2018.

[35] R. Agarwal, M. Schwarzer, P. S. Castro, A. C. Courville, and M. G. Bellemare, "Deep reinforcement learning at the edge of the statistical precipice," in *Advances in Neural Information Processing Systems 34*, 2021, arXiv:2108.13264.

[36] A. Ilyas, L. Engstrom, S. Santurkar, D. Tsipras, F. Janoos, L. Rudolph, and A. Madry, "A closer look at deep policy gradients," in *Proc. ICLR*, 2020, arXiv:1811.02553.

[37] L. P. Kaelbling, M. L. Littman, and A. W. Moore, "Reinforcement learning: A survey," *Journal of Artificial Intelligence Research*, vol. 4, pp. 237–285, 1996, doi: 10.1613/jair.301.

[38] J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, and P. Abbeel, "Domain randomization for transferring deep neural networks from simulation to the real world," in *Proc. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2017, pp. 23–30, arXiv:1703.06907.

## Appendix A. Reproducibility Checklist

Status legend: **Y** verified in this work, **P** partial, **N** not satisfied.

| # | Item | Status | Evidence / requirement |
|---|---|---|---|
| A1 | Source code available | Y | `northstar/` package, 7,993 lines across 40 modules |
| A2 | Exact hyper-parameters recorded | Y | `config.json` snapshot in each experiment directory; Table in §10.2 |
| A3 | Environment and library versions recorded | Y | Per-run software table (Python 3.14.4, torch 2.15.0+cpu, numpy 2.5.5) |
| A4 | Hardware recorded | P | CPU model absent from logs; operator reports i5 4th gen, 16 GB |
| A5 | Seeds recorded | Y | Training 7, evaluation 428,045,383, both in every summary |
| A6 | Deterministic training | Y | Three runs agree to 5 decimals (§14.5) |
| A7 | Evaluation stream disjoint from training | Y | Hash-derived streams, Eq. 24 |
| A8 | Evaluation protocol fixed across checkpoints | Y | Same 24 map seeds for every checkpoint |
| A9 | Metrics logged per iteration | Y | `metrics.jsonl`, 377 k records in total |
| A10 | Reward terms logged separately | Y | `reward_components` in episode summaries |
| A11 | Model weights archived | **N** | Every `versions/` directory is empty; no `best.pt` |
| A12 | Charts and CSV exports archived | **N** | Reports reference files that are not in the archive |
| A13 | Multi-seed replication | **N** | One seed for every long run |
| A14 | Statistical reporting (CI) | **N** | No confidence intervals |
| A15 | Baseline comparison | **N** | None implemented |
| A16 | One-command reproduction of a figure | P | Possible from `metrics.jsonl`; scripts are not in the repository |
| A17 | Unit tests for simulator and learner | Y | 140 tests, 17 files |
| A18 | Claim-to-evidence traceability | Y | Every number in §14 is tied to a run and iteration |

## Appendix B. Missing Experimental Evidence

Ordered by the amount of interpretation each would change per unit of compute. Costs assume the measured rate of ~1,100 steps/s and 1,024 steps/iteration.

| # | Missing experiment | Claim it would establish or refute | Estimated cost |
|---|---|---|---|
| B1 | Evaluate `best.pt` on 100 episodes per difficulty (all four presets) | Whether the trained policy navigates hard and extreme maps at all | Minutes |
| B2 | Five seeds × 30 k iterations | Seed variance of the learning curve; whether the plateau is general | ~12 h |
| B3 | Reward ablation (collision penalty, progress scale, speed-scaled penalty) | Whether the 30 % collision rate is a reward-design artefact | ~4 h per arm |
| B4 | Baseline: random, greedy potential-field, tabular Q-learning | Whether PPO is buying anything over trivial controllers | ~2 h |
| B5 | Evolution-strategy baseline on 22,277 parameters | The evolutionary question the project framing implies | ~20 h |
| B6 | Easy→hard transfer (train easy only, test all four) | Whether the policy generalises across map families | ~8 h |
| B7 | Evaluation-budget study (12 vs 48 vs 100 episodes per block) | How much of the reported variance is estimator noise | Minutes per checkpoint |
| B8 | Observation ablation (remove degenerate features, fewer rays) | Whether the 39-dim vector is over- or under-specified | ~4 h per arm |
| B9 | Maze start-goal confound study (D9) | Whether extreme-map performance is topology or route length | ~1 h |
| B10 | Energy measurement | Any efficiency claim beyond wall clock | Requires instrumentation |

## Appendix C. Possible Future Research Contributions

These are framed as contributions a follow-up study could defend, in descending order of feasibility.

1. **A public, deterministic 2D navigation benchmark with provably disjoint evaluation streams.** The seed-derivation scheme plus four validated difficulty presets is a reusable artefact; the contribution would be packaging it with fixed evaluation maps and reference results.
2. **A reward-design study for clearance-aware navigation.** The argument in §15.3 (collision cost = ten metres of progress) is testable with a small ablation grid and would produce a transferable rule of thumb for shaping collision penalties.
3. **A negative-result case study on long-budget PPO.** 67 hours of PPO with a fully preserved log, showing entropy collapse and a flat success curve, is a useful data point for the claim that more optimisation time is not the binding constraint in small navigation tasks.
4. **An evaluation-variance analysis for checkpoint selection.** The promote-on-any-improvement rule is common; quantifying how often it selects a lucky checkpoint on 24 episodes would generalise beyond this project.
5. **A reproducible-study template for student research.** The experiment recorder, per-run reports and audit trail could be published as a template for small RL projects that need credible records.
6. **A PPO-versus-ES comparison at fixed parameter count and budget.** Only meaningful once an ES baseline exists (Appendix B5); the environment is small enough that the comparison is affordable.
7. **A curriculum over generators.** Scatter → mixed → maze ordering with a measured transfer curve would test whether procedural generation ordering matters at this scale.
8. **A dynamics upgrade.** Replacing the kinematic model with a dynamic bicycle model would make the two placeholder observation dimensions informative and would allow a controlled study of partial observability under slip.

## Appendix D. Code Map

| Path | Lines | Role |
|---|---|---|
| `northstar/config.py` | 700+ | Typed configuration, presets, strict validation |
| `northstar/sim/geometry.py` | 235 | OBB, SAT, ray casting |
| `northstar/sim/car.py` | 200 | Actuators + kinematic bicycle |
| `northstar/sim/world.py` | 179 | Substeps, collision, sensors |
| `northstar/sim/mapgen.py` | 420 | Generators, occupancy, flood fill, placement |
| `northstar/env/actions.py` | 60 | Four actions to actuator targets |
| `northstar/env/observation.py` | 160 | 39-dimensional observation |
| `northstar/env/rewards.py` | 110 | Shaped reward with per-term output |
| `northstar/env/driving_env.py` | 258 | Gym-like environment |
| `northstar/rl/policy.py` | 140 | Actor-critic MLP |
| `northstar/rl/rollout.py` | 160 | Rollout buffer and GAE |
| `northstar/rl/ppo.py` | 180 | Clipped PPO update |
| `northstar/rl/vec_env.py` | 273 | Serial and subprocess vectorisation |
| `northstar/training/trainer.py` | 566 | Training loop, evaluation, checkpoints |
| `northstar/training/checkpoint.py` | 258 | Promotion, snapshots, resume |
| `northstar/eval/evaluator.py` | 160 | Fixed-seed evaluation |
| `northstar/experiments/*` | 2,079 | Layout, recorder, metadata, report, charts |
| `northstar/viz/*` | 805 | Live viewer, renderer, dashboard |
| `tests/*` | 17 files, 140 tests | Simulator, environment, learner, records |

## Appendix E. Artifact Inventory

The analysis in this paper is based on `northstar_reports/`, an archive containing:

| Item | Count | Notes |
|---|---|---|
| Experiment reports (`report.md`) | 11 | experiment_001, 003–012 |
| Run summaries (`summary.json`) | 11 | `nex_run` has none |
| Metric logs (`metrics.jsonl`) | 11 | 377 k records, 370 MB total |
| Evaluation blocks | 26,083 + 141 | Long run plus short runs |
| Model checkpoints | **0** | All `versions/` directories empty |
| Chart files | **0** | Referenced, not present |
| CSV exports | **0** | Referenced, not present |

## Appendix F. Review Notes

Two reviews were performed before finalising this document and are recorded in `paper/REVIEW.md`: a technical consistency review (every number traced to a report, summary or metric record; every equation checked against the source) and a reference verification review (identifiers checked against publisher metadata for the items whose DOIs or arXiv numbers were not independently known). The review file also lists the checks that could not be completed, in particular the absence of weights, which prevents any re-evaluation.

