<p align="center">
  <img src="assets/silent-listener-logo.png" alt="Silent Listener mascot: a curious robot detective holding a magnifying glass" width="285" />
</p>

<p align="center">
  <img src="assets/title-wordart.svg" alt="I Spy with My LLM Eye — Inferring Agent-Based Model Rules through Iterative Observation and Statistical Feedback" width="900" />
</p>

<p align="center"><em>Observe the world. Question its behavior. Discover the rules.</em></p>

---

## The vision

**What if a language model could discover the rules of a simulated world without ever seeing its source code?**

*I Spy with My LLM Eye* explores whether a small, locally deployed large language model (LLM) can act as an **external scientific observer** of an agent-based model (ABM). Rather than controlling agents or being embedded in their decision-making, the LLM watches the behavior that emerges from their interactions and attempts to infer the hidden rules that produce it.

The aim is not simply to describe what happens in a simulation. It is to move **from observation to explanation**: proposing falsifiable hypotheses, predicting what should happen under new conditions, confronting those predictions with statistical evidence, and refining the hypotheses accordingly.

## A world of agents, an observer of rules

Agent-based models generate complex collective phenomena from comparatively simple local interactions. A flock forms without any bird being instructed to create a flock; patterns of segregation can emerge without any individual agent having a global plan.

These emergent outcomes are visible. Their underlying mechanisms, however, are not necessarily obvious to an observer. Several different rules may even produce similar-looking behavior.

This project asks whether an LLM can navigate that ambiguity by treating the simulation as an object of scientific inquiry rather than as a conversational task.

## The scientific loop

<p align="center"><strong>Simulate &rarr; Observe &rarr; Hypothesize &rarr; Test &rarr; Revise &rarr; Repeat</strong></p>

The research follows an iterative cycle:

1. **Observe.** Run controlled ABM simulations and collect permitted observations of individual and collective behavior.
2. **Hypothesize.** Ask the external *Silent Listener* to formulate candidate rules, express their expected consequences, and identify uncertainties.
3. **Test.** Design new simulation conditions that could distinguish competing explanations, and evaluate relevant outcomes with statistical model checking.
4. **Revise.** Feed the evidence back to the observer, which may strengthen, refine, replace, or reject its hypotheses.
5. **Remember.** Preserve the evolving hypotheses, supporting evidence, rejected alternatives, and experimental history across rounds.

The objective is **progressive rule discovery**, not one-shot pattern recognition.

## Research questions

The project investigates whether an external LLM can:

- Infer local behavioral mechanisms from observed agent interactions and emergent dynamics.
- Improve the quality of its hypotheses through iterative experimentation and statistically grounded feedback.
- Distinguish between alternative rules that initially appear consistent with the same observations.
- Generalize its inferred explanations to previously unseen simulation conditions.

A central evaluation question is whether feedback and experimentation lead to improvements **beyond what the same model can infer from a single observation round**.

## Experimental worlds

**Boids — Collective motion.** Flocking provides a testbed for recovering local interaction principles from positions, movements, and changes in group structure.

**Schelling — Emergent segregation.** Residential segregation offers a complementary setting in which local preferences and movements give rise to large-scale spatial patterns.

Together, these environments provide qualitatively different forms of emergence with known underlying rules. Those rules serve as a **ground truth for evaluation** but remain hidden from the observer during discovery.

## An evidence-driven approach

The project brings together three complementary elements:

| Component | Scientific role |
| :-- | :-- |
| **Mesa** | Provides the agent-based worlds and controlled simulations. |
| **Silent Listener, powered by vLLM** | Runs an LLM locally, outside the ABM, to develop and revise hypotheses. |
| **MultiVeStA** | Supports statistical model checking of observable properties and comparisons between experimental conditions. |

The intended LLM inference mode is **local and offline**, invoked from Python through a vLLM engine without requiring a separately managed inference server. The experimental design is also intended to remain mindful of limited GPU resources.

Statistical evidence can support or challenge the **predictions** of a hypothesis; it does not, by itself, prove that the inferred rule is the true underlying mechanism. Consequently, the research distinguishes between predictive adequacy, statistical uncertainty, and agreement with the hidden ground-truth rules. The LLM's own confidence assessments are not treated as statistical confidence intervals.

## Building on prior research

This project takes inspiration from two lines of work:

- *Statistical Model Checking of Python Agent-Based Models: An Integration of MultiVeStA and Mesa* — demonstrating statistically grounded analysis of Mesa models.
- *Towards Agentic Agent-Based Models: Feasibility, Performance, and Statistical Model Checking* — investigating the reliability and computational consequences of introducing LLM-driven decisions into an ABM.

**Our change of perspective is deliberate:** instead of asking what happens when an LLM **acts inside** a simulated world, we ask what an LLM can **learn about** that world by observing it from outside.

## Scope and research status

This repository is intended as a research workspace for the design, experiments, and evaluation of the *Silent Listener* approach. The project focuses **exclusively on an external observer**: agents retain their original, non-LLM rules throughout the study.

The methodology and claims will be refined through experimentation. Until supported by results, autonomous rule discovery remains a **research hypothesis**, not an established capability.

---

<p align="center"><em>Sometimes the most interesting agent is the one that never enters the simulation.</em></p>
