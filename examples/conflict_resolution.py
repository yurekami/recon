"""
Conflict Resolution Example

Demonstrates how the ReCoN network detects and resolves conflicts
through the attention schema and coherence maximization.

This models the CIMC hypothesis that consciousness functions as
a "cortical conductor" directing attention to inconsistencies.
"""

from recon import (
    ReCoNNetwork, NetworkConfig,
    Node, NodeType, Belief, Constraint
)


def create_conflicting_network():
    """Create a network with intentional conflicts."""
    config = NetworkConfig(
        conflict_threshold=0.25,
        coherence_learning_rate=0.2
    )
    network = ReCoNNetwork(config)

    # Create three nodes with conflicting beliefs about "the answer"
    node_a = network.add_node(
        "agent_alpha",
        NodeType.CONCEPTUAL,
        initial_beliefs={
            "answer": (42.0, 0.9),
            "certainty": (0.8, 0.7)
        }
    )

    node_b = network.add_node(
        "agent_beta",
        NodeType.CONCEPTUAL,
        initial_beliefs={
            "answer": (37.0, 0.85),  # Different answer!
            "certainty": (0.7, 0.6)
        }
    )

    node_c = network.add_node(
        "agent_gamma",
        NodeType.CONCEPTUAL,
        initial_beliefs={
            "answer": (50.0, 0.7),  # Yet another answer!
            "certainty": (0.6, 0.5)
        }
    )

    # Observer node (self-model)
    observer = network.add_node(
        "observer",
        NodeType.SELF_MODEL,
        initial_beliefs={
            "conflict_detected": (1.0, 0.5),
            "resolution_needed": (1.0, 0.8)
        }
    )

    # Connect all conceptual nodes
    network.connect(node_a, node_b)
    network.connect(node_b, node_c)
    network.connect(node_a, node_c)
    network.connect(observer, node_a, weight=0.3)
    network.connect(observer, node_b, weight=0.3)
    network.connect(observer, node_c, weight=0.3)

    # They should all agree (compatibility constraint)
    network.add_constraint(Constraint(
        node_ids=[node_a.id, node_b.id, node_c.id],
        constraint_type="compatibility",
        weight=1.0
    ))

    return network


def main():
    print("=" * 60)
    print("ReCoN Conflict Resolution Example")
    print("=" * 60)

    network = create_conflicting_network()

    print("\n1. Initial Conflicting States:")
    for node in network.nodes.values():
        if node.node_type == NodeType.CONCEPTUAL:
            answer = node.representation.beliefs.get('answer')
            if answer:
                print(f"  {node.name}: answer = {answer.content:.1f} (conf: {answer.confidence:.2f})")

    print("\n2. Running conflict resolution...")
    print("-" * 40)

    conflict_history = []
    coherence_history = []

    for tick in range(100):
        metrics = network.tick()
        state = network.get_consciousness_state()

        conflict_history.append(metrics.conflict_count)
        coherence_history.append(metrics.overall())

        if tick % 20 == 0:
            attention = network.attention_schema.state
            print(f"Tick {tick:3d}:")
            print(f"  Coherence: {metrics.overall():.3f}")
            print(f"  Conflicts: {metrics.conflict_count}")
            print(f"  Attention: {attention.focus_node_id} ({attention.focus_reason})")

    print("-" * 40)

    print("\n3. Final Resolved States:")
    for node in network.nodes.values():
        if node.node_type == NodeType.CONCEPTUAL:
            answer = node.representation.beliefs.get('answer')
            if answer:
                print(f"  {node.name}: answer = {answer.content:.1f} (conf: {answer.confidence:.2f})")

    print("\n4. Convergence Analysis:")
    answers = []
    for node in network.nodes.values():
        if node.node_type == NodeType.CONCEPTUAL:
            answer = node.representation.beliefs.get('answer')
            if answer:
                answers.append(answer.content)

    if answers:
        spread = max(answers) - min(answers)
        avg = sum(answers) / len(answers)
        print(f"  Average answer: {avg:.2f}")
        print(f"  Spread (max-min): {spread:.2f}")
        print(f"  Initial spread: 13.0 (50 - 37)")
        print(f"  Convergence: {100 * (1 - spread/13):.1f}%")

    print("\n5. Conflict Resolution Timeline:")
    print(f"  Initial conflicts: {conflict_history[0]}")
    print(f"  Final conflicts: {conflict_history[-1]}")
    print(f"  Peak coherence: {max(coherence_history):.3f}")

    print("\n6. Consciousness State:")
    state = network.get_consciousness_state()
    print(f"  Aware: {state['is_aware']}")
    print(f"  Report: {state['awareness_report']}")

    return network


if __name__ == "__main__":
    main()
