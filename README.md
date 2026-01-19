# ReCoN: Request Confirmation Networks

A distributed coherence-maximization framework for machine consciousness research, based on the theoretical framework proposed by the California Institute for Machine Consciousness (CIMC).

## Overview

ReCoN implements the hypothesis that consciousness emerges from **coherence-maximizing dynamics** in distributed representational systems. Key concepts:

- **Coherence Maximization**: Consciousness functions as a pattern that minimizes constraint violations across mental representations
- **Second-Order Perception**: Awareness of awareness - the system perceiving its own perceptual states
- **Attention as Conflict Detection**: Attention flows to inconsistencies requiring resolution
- **Distributed Message Passing**: Beliefs negotiate through request-confirmation protocols

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      ReCoN Network                          │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                   Attention Schema                   │   │
│  │  (Conflict Detection + Focus Allocation)             │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Second-Order Perception                 │   │
│  │  (Meta-representation of system state)               │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │  Node A  │──│  Node B  │──│  Node C  │──│  Node D  │   │
│  │(Percept) │  │(Concept) │  │(Predict) │  │ (Self)   │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
│       │              │              │              │        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Coherence Engine                        │   │
│  │  (Constraint Satisfaction + Belief Updates)          │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                Message Bus                           │   │
│  │  (Request/Confirmation Protocol)                     │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from recon import ReCoNNetwork, NodeType, Constraint

# Create network
network = ReCoNNetwork()

# Add nodes representing mental models
visual = network.add_node("visual", NodeType.PERCEPTUAL, {"color": ("red", 0.9)})
concept = network.add_node("apple", NodeType.CONCEPTUAL, {"category": ("fruit", 0.8)})

# Connect nodes
network.connect(visual, concept)

# Add coherence constraint
network.add_constraint(Constraint(
    node_ids=[visual.id, concept.id],
    constraint_type="compatibility"
))

# Run simulation
for _ in range(100):
    network.tick()

# Check consciousness state
state = network.get_consciousness_state()
print(f"Aware: {state['is_aware']}")
print(f"Coherence: {state['coherence']['overall']:.3f}")
```

## Core Components

### Node
Representational units holding beliefs with confidence levels.

```python
node = Node("perception", NodeType.PERCEPTUAL)
node.representation.add_belief("temperature", Belief(content=25.0, confidence=0.8))
```

### Coherence Engine
Implements coherence maximization through constraint satisfaction.

```python
engine = CoherenceEngine(learning_rate=0.1)
metrics = engine.compute_metrics(nodes, constraints)
engine.maximize_coherence(nodes, constraints, iterations=10)
```

### Attention Schema
Tracks and allocates attention based on conflicts and salience.

```python
schema = AttentionSchema(conflict_detector)
state = schema.update(nodes, metrics, timestamp)
# state.focus_node_id, state.focus_reason, etc.
```

### Second-Order Perception
Meta-representational system enabling awareness of awareness.

```python
second_order = SecondOrderPerception(attention_schema)
second_order.update(nodes, metrics, timestamp)
print(second_order.get_awareness_report())
```

## Examples

### Simple Perception
```bash
python examples/simple_perception.py
```

### Conflict Resolution
```bash
python examples/conflict_resolution.py
```

## Testing

```bash
python -m pytest tests/ -v
```

Or directly:
```bash
python tests/test_recon.py
```

## Theoretical Background

Based on the CIMC whitepaper "The California Institute for Machine Consciousness Research Program" (Bach et al., 2025).

Key hypotheses implemented:
1. **Genesis Hypothesis**: Consciousness emerges as an early-stage learning algorithm
2. **Coherence Hypothesis**: Consciousness maximizes constraint satisfaction across representations
3. **Second-Order Perception**: Phenomenology consists of perception of perception

## License

MIT License

## References

- Bach, J. and Sorensen, H. (2025). The Machine Consciousness Hypothesis.
- von der Malsburg, C. (1999). The what and why of binding: The modeler's perspective.
- Friston, K. (2010). The free-energy principle: A unified brain theory?
- Graziano, M. S. A. (2013). Consciousness and the Social Brain.
