"""
Simple Perception Example

Demonstrates the ReCoN network processing conflicting perceptual inputs
and achieving coherence through distributed message passing.

This example simulates:
1. Two perceptual nodes receiving conflicting information
2. A conceptual node trying to integrate them
3. A self-model node observing the process (second-order perception)
4. The network achieving coherence through constraint satisfaction
"""

from recon import (
    ReCoNNetwork, NetworkConfig,
    Node, NodeType, Belief, Representation, Constraint
)


def main():
    print("=" * 60)
    print("ReCoN Simple Perception Example")
    print("Based on CIMC Machine Consciousness Hypothesis")
    print("=" * 60)

    # Create network with custom config
    config = NetworkConfig(
        coherence_learning_rate=0.15,
        conflict_threshold=0.3,
        auto_coherence_maximize=True
    )
    network = ReCoNNetwork(config)

    # Create nodes representing different mental models
    print("\n1. Creating nodes...")

    # Perceptual nodes - receive raw sensory input
    visual = network.add_node(
        "visual_perception",
        NodeType.PERCEPTUAL,
        initial_beliefs={
            "object_size": (10.0, 0.8),
            "object_color": ("red", 0.9),
            "object_distance": (5.0, 0.7)
        }
    )

    tactile = network.add_node(
        "tactile_perception",
        NodeType.PERCEPTUAL,
        initial_beliefs={
            "object_size": (12.0, 0.75),  # Slight conflict with visual!
            "object_texture": ("smooth", 0.85),
            "object_temperature": (20.0, 0.9)
        }
    )

    # Conceptual node - integrates perceptions into concepts
    object_concept = network.add_node(
        "object_concept",
        NodeType.CONCEPTUAL,
        initial_beliefs={
            "object_identity": ("apple", 0.6),
            "object_category": ("fruit", 0.7)
        }
    )

    # Predictive node - makes predictions
    predictor = network.add_node(
        "predictor",
        NodeType.PREDICTIVE,
        initial_beliefs={
            "object_size": (11.0, 0.5),  # Prediction about size
            "expected_color": ("red", 0.6)
        }
    )

    # Self-model node - observes own processing (second-order perception)
    self_model = network.add_node(
        "self_model",
        NodeType.SELF_MODEL,
        initial_beliefs={
            "processing_state": ("perceiving", 0.8),
            "attention_target": ("visual", 0.5)
        }
    )

    print(f"  Created {len(network.nodes)} nodes")

    # Connect nodes
    print("\n2. Connecting nodes...")
    network.connect(visual, object_concept, weight=1.0)
    network.connect(tactile, object_concept, weight=1.0)
    network.connect(visual, tactile, weight=0.5)  # Cross-modal
    network.connect(predictor, visual, weight=0.7)
    network.connect(predictor, tactile, weight=0.7)
    network.connect(self_model, visual, weight=0.3)
    network.connect(self_model, object_concept, weight=0.3)

    # Add constraints
    print("\n3. Adding constraints...")

    # Visual and tactile should agree on object properties
    constraint1 = Constraint(
        node_ids=[visual.id, tactile.id],
        constraint_type="compatibility",
        weight=1.0
    )
    network.add_constraint(constraint1)

    # Predictions should match perceptions
    constraint2 = Constraint(
        node_ids=[predictor.id, visual.id],
        constraint_type="compatibility",
        weight=0.8
    )
    network.add_constraint(constraint2)

    # Concept should be coherent with perceptions
    constraint3 = Constraint(
        node_ids=[object_concept.id, visual.id, tactile.id],
        constraint_type="compatibility",
        weight=0.9
    )
    network.add_constraint(constraint3)

    print(f"  Added {len(network.constraints)} constraints")

    # Initial state
    print("\n4. Initial network state:")
    print(network.visualize_text())

    # Run simulation
    print("\n5. Running simulation (50 ticks)...")
    print("-" * 40)

    for tick in range(50):
        metrics = network.tick()

        # Print progress every 10 ticks
        if tick % 10 == 0:
            state = network.get_consciousness_state()
            print(f"Tick {tick:3d}: coherence={metrics.overall():.3f}, "
                  f"conflicts={metrics.conflict_count}, "
                  f"aware={state['is_aware']}")

    print("-" * 40)

    # Final state
    print("\n6. Final network state:")
    print(network.visualize_text())

    # Consciousness state
    print("\n7. Consciousness State:")
    state = network.get_consciousness_state()
    print(f"  Is Aware: {state['is_aware']}")
    print(f"  Awareness Report: {state['awareness_report']}")
    print(f"  Overall Coherence: {state['coherence'].get('overall', 0):.3f}")
    print(f"  Active Conflicts: {state['active_conflicts']}")

    # Second-order perception
    print("\n8. Second-Order Perception (Meta-Awareness):")
    meta = state['second_order']
    print(f"  Is Perceiving: {meta.get('is_perceiving', False)}")
    print(f"  Current Percepts: {len(meta.get('current_percepts', []))}")
    print(f"  Coherence State: {meta.get('coherence_state', {})}")

    # Show how beliefs converged
    print("\n9. Belief Convergence (object_size):")
    for node_id, node in network.nodes.items():
        if 'object_size' in node.representation.beliefs:
            belief = node.representation.beliefs['object_size']
            print(f"  {node.name}: {belief.content:.2f} (confidence: {belief.confidence:.2f})")

    # Metrics over time
    print("\n10. Coherence Over Time:")
    history = network.metrics_history
    if history:
        initial = history[0].overall() if history else 0
        final = history[-1].overall() if history else 0
        print(f"  Initial: {initial:.3f}")
        print(f"  Final: {final:.3f}")
        print(f"  Improvement: {(final - initial) * 100:.1f}%")

    print("\n" + "=" * 60)
    print("Example complete!")
    print("=" * 60)

    return network


if __name__ == "__main__":
    main()
