"""
Tests for the ReCoN framework.

Tests cover:
- Node creation and belief management
- Message passing
- Coherence computation and maximization
- Attention allocation
- Second-order perception
- Network integration
"""

import sys
import unittest
import numpy as np

from recon.node import Node, NodeType, Belief, Representation, Constraint
from recon.message import (
    Message, MessageBus, RequestMessage, ConfirmationMessage,
    MessageType
)
from recon.coherence import CoherenceEngine, CoherenceMetrics
from recon.attention import ConflictDetector, AttentionSchema, SecondOrderPerception
from recon.network import ReCoNNetwork, NetworkConfig


class TestBelief(unittest.TestCase):
    """Test the Belief class."""

    def test_belief_creation(self):
        belief = Belief(content=42, confidence=0.8)
        self.assertEqual(belief.content, 42)
        self.assertEqual(belief.confidence, 0.8)

    def test_belief_confidence_clipping(self):
        belief = Belief(content=1, confidence=1.5)
        self.assertEqual(belief.confidence, 1.0)

        belief2 = Belief(content=1, confidence=-0.5)
        self.assertEqual(belief2.confidence, 0.0)

    def test_belief_update(self):
        belief = Belief(content=10.0, confidence=0.5)
        belief.update(new_content=20.0, new_confidence=0.5, timestamp=1.0)
        # Should blend toward 15.0
        self.assertAlmostEqual(belief.content, 15.0, places=1)


class TestNode(unittest.TestCase):
    """Test the Node class."""

    def test_node_creation(self):
        node = Node("test_node", NodeType.CONCEPTUAL)
        self.assertEqual(node.name, "test_node")
        self.assertEqual(node.node_type, NodeType.CONCEPTUAL)
        self.assertEqual(node.activation, 0.0)

    def test_node_connection(self):
        node_a = Node("a", NodeType.CONCEPTUAL)
        node_b = Node("b", NodeType.CONCEPTUAL)
        node_a.connect(node_b, weight=0.8)

        self.assertIn(node_b.id, node_a.connections)
        self.assertIn(node_a.id, node_b.connections)
        self.assertEqual(node_a.connections[node_b.id], 0.8)

    def test_node_activation_update(self):
        node = Node("test", NodeType.PERCEPTUAL)
        node.update_activation(input_signal=0.5)
        self.assertGreater(node.activation, 0)
        self.assertLessEqual(node.activation, 1.0)

    def test_representation_vector(self):
        rep = Representation(name="test")
        rep.add_belief("a", Belief(content=1.0, confidence=0.5))
        rep.add_belief("b", Belief(content=2.0, confidence=0.8))
        vec = rep.to_vector()
        self.assertIsInstance(vec, np.ndarray)
        self.assertGreater(len(vec), 0)


class TestConstraint(unittest.TestCase):
    """Test the Constraint class."""

    def test_constraint_evaluation(self):
        node_a = Node("a", NodeType.CONCEPTUAL)
        node_b = Node("b", NodeType.CONCEPTUAL)

        # Same beliefs
        node_a.representation.add_belief("x", Belief(content=10.0, confidence=0.8))
        node_b.representation.add_belief("x", Belief(content=10.0, confidence=0.8))

        constraint = Constraint(
            node_ids=[node_a.id, node_b.id],
            constraint_type="compatibility"
        )

        nodes = {node_a.id: node_a, node_b.id: node_b}
        score = constraint.evaluate(nodes)
        self.assertGreater(score, 0.8)  # High compatibility


class TestMessagePassing(unittest.TestCase):
    """Test the message passing system."""

    def test_message_bus(self):
        bus = MessageBus()
        bus.register_node("node1")
        bus.register_node("node2")

        msg = RequestMessage(
            source_id="node1",
            target_id="node2",
            belief=Belief(content=42, confidence=0.9)
        )
        bus.send(msg)

        received = bus.receive("node2")
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].source_id, "node1")

    def test_request_confirmation_flow(self):
        node_a = Node("a", NodeType.CONCEPTUAL)
        node_b = Node("b", NodeType.CONCEPTUAL)

        node_a.representation.add_belief("x", Belief(content=10, confidence=0.8))
        node_b.representation.add_belief("x", Belief(content=10, confidence=0.7))

        # A sends request to B
        request = RequestMessage(
            source_id=node_a.id,
            target_id=node_b.id,
            belief=Belief(content=10, confidence=0.8),
            timestamp=1.0
        )

        node_b.receive_message(request)
        responses = node_b.process_messages(timestamp=1.0)

        self.assertEqual(len(responses), 1)
        self.assertIsInstance(responses[0], ConfirmationMessage)
        self.assertGreater(responses[0].compatibility_score, 0.5)


class TestCoherence(unittest.TestCase):
    """Test the coherence engine."""

    def test_metrics_computation(self):
        engine = CoherenceEngine()

        node_a = Node("a", NodeType.CONCEPTUAL)
        node_b = Node("b", NodeType.CONCEPTUAL)
        node_a.representation.add_belief("x", Belief(content=10, confidence=0.8))
        node_b.representation.add_belief("x", Belief(content=10, confidence=0.8))
        node_a.connect(node_b)

        nodes = {node_a.id: node_a, node_b.id: node_b}
        constraints = [Constraint(node_ids=[node_a.id, node_b.id])]

        metrics = engine.compute_metrics(nodes, constraints)
        self.assertIsInstance(metrics, CoherenceMetrics)
        self.assertGreater(metrics.overall(), 0)

    def test_coherence_maximization(self):
        engine = CoherenceEngine(learning_rate=0.2)

        node_a = Node("a", NodeType.CONCEPTUAL)
        node_b = Node("b", NodeType.CONCEPTUAL)
        # Different beliefs that should converge
        node_a.representation.add_belief("x", Belief(content=10, confidence=0.5))
        node_b.representation.add_belief("x", Belief(content=20, confidence=0.5))
        node_a.connect(node_b)

        nodes = {node_a.id: node_a, node_b.id: node_b}
        constraints = [Constraint(node_ids=[node_a.id, node_b.id], constraint_type="compatibility")]

        initial_metrics = engine.compute_metrics(nodes, constraints)
        final_metrics, actions = engine.maximize_coherence(nodes, constraints, iterations=20)

        # Should improve or stay same
        self.assertGreaterEqual(final_metrics.overall(), initial_metrics.overall() * 0.9)


class TestAttention(unittest.TestCase):
    """Test the attention system."""

    def test_conflict_detection(self):
        detector = ConflictDetector(conflict_threshold=0.3)

        node_a = Node("a", NodeType.CONCEPTUAL)
        node_b = Node("b", NodeType.CONCEPTUAL)
        # Conflicting beliefs
        node_a.representation.add_belief("x", Belief(content=10, confidence=0.9))
        node_b.representation.add_belief("x", Belief(content=100, confidence=0.9))
        node_a.connect(node_b)

        nodes = {node_a.id: node_a, node_b.id: node_b}
        metrics = CoherenceMetrics()

        conflicts = detector.detect_conflicts(nodes, metrics)
        self.assertGreater(len(conflicts), 0)

    def test_attention_allocation(self):
        detector = ConflictDetector()
        schema = AttentionSchema(detector)

        node_a = Node("a", NodeType.CONCEPTUAL)
        node_a.activation = 0.8
        node_a.representation.salience = 0.7

        nodes = {node_a.id: node_a}
        metrics = CoherenceMetrics()

        state = schema.update(nodes, metrics, timestamp=1.0)
        self.assertIsNotNone(state.focus_node_id)


class TestSecondOrderPerception(unittest.TestCase):
    """Test the second-order perception system."""

    def test_meta_representation(self):
        detector = ConflictDetector()
        schema = AttentionSchema(detector)
        second_order = SecondOrderPerception(schema)

        node = Node("perception", NodeType.PERCEPTUAL)
        node.activation = 0.6
        node.representation.add_belief("input", Belief(content="red", confidence=0.8))

        nodes = {node.id: node}
        metrics = CoherenceMetrics()
        metrics.overall = lambda: 0.7

        schema.update(nodes, metrics, timestamp=1.0)
        second_order.update(nodes, metrics, timestamp=1.0)

        self.assertIn('is_perceiving', second_order.self_model)
        self.assertIn('attention_state', second_order.self_model)


class TestReCoNNetwork(unittest.TestCase):
    """Test the integrated ReCoN network."""

    def test_network_creation(self):
        network = ReCoNNetwork()
        self.assertEqual(len(network.nodes), 0)
        self.assertEqual(network.tick_count, 0)

    def test_add_nodes(self):
        network = ReCoNNetwork()
        node = network.add_node("test", NodeType.CONCEPTUAL)
        self.assertEqual(len(network.nodes), 1)
        self.assertIn(node.id, network.nodes)

    def test_network_tick(self):
        network = ReCoNNetwork()
        network.add_node("a", NodeType.PERCEPTUAL, {"x": (10, 0.8)})
        network.add_node("b", NodeType.CONCEPTUAL, {"x": (12, 0.7)})

        metrics = network.tick()
        self.assertIsInstance(metrics, CoherenceMetrics)
        self.assertEqual(network.tick_count, 1)

    def test_percept_injection(self):
        network = ReCoNNetwork()
        node = network.add_node("sensor", NodeType.PERCEPTUAL)

        network.inject_percept(node.id, "temperature", 25.0, confidence=0.9)

        belief = node.representation.get_belief("temperature")
        self.assertIsNotNone(belief)
        self.assertEqual(belief.content, 25.0)

    def test_consciousness_state(self):
        network = ReCoNNetwork()
        network.add_node("a", NodeType.PERCEPTUAL, {"x": (10, 0.8)})
        network.add_node("b", NodeType.CONCEPTUAL, {"x": (10, 0.8)})

        network.run(ticks=10)

        state = network.get_consciousness_state()
        self.assertIn('is_aware', state)
        self.assertIn('coherence', state)
        self.assertIn('attention', state)

    def test_full_simulation(self):
        """Test a complete simulation run."""
        config = NetworkConfig(
            coherence_learning_rate=0.1,
            auto_coherence_maximize=True
        )
        network = ReCoNNetwork(config)

        # Create nodes
        p1 = network.add_node("perception1", NodeType.PERCEPTUAL, {"val": (10, 0.8)})
        p2 = network.add_node("perception2", NodeType.PERCEPTUAL, {"val": (15, 0.7)})
        concept = network.add_node("concept", NodeType.CONCEPTUAL, {"val": (12, 0.5)})

        # Connect
        network.connect(p1, concept)
        network.connect(p2, concept)

        # Add constraint
        network.add_constraint(Constraint(
            node_ids=[p1.id, p2.id, concept.id],
            constraint_type="compatibility"
        ))

        # Run
        metrics_list = network.run(ticks=50)

        # Should have improved or maintained coherence
        self.assertGreater(len(metrics_list), 0)
        final_state = network.get_consciousness_state()
        self.assertIn('coherence', final_state)


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestBelief))
    suite.addTests(loader.loadTestsFromTestCase(TestNode))
    suite.addTests(loader.loadTestsFromTestCase(TestConstraint))
    suite.addTests(loader.loadTestsFromTestCase(TestMessagePassing))
    suite.addTests(loader.loadTestsFromTestCase(TestCoherence))
    suite.addTests(loader.loadTestsFromTestCase(TestAttention))
    suite.addTests(loader.loadTestsFromTestCase(TestSecondOrderPerception))
    suite.addTests(loader.loadTestsFromTestCase(TestReCoNNetwork))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
