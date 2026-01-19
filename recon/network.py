"""
Network: The ReCoN network integrating all components.

This is the main class that brings together:
- Nodes (representational units)
- Message passing (distributed communication)
- Coherence engine (constraint satisfaction)
- Attention schema (focus and conflict detection)
- Second-order perception (meta-awareness)

The ReCoN network implements the CIMC hypothesis that consciousness
emerges from coherence-maximizing dynamics in a distributed system.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
import numpy as np
from uuid import uuid4

from .node import Node, NodeType, Belief, Representation, Constraint
from .message import (
    Message, MessageBus, RequestMessage, ConfirmationMessage,
    BroadcastMessage, AttentionMessage
)
from .coherence import CoherenceEngine, CoherenceMetrics, CoherenceOptimizer
from .attention import AttentionSchema, ConflictDetector, SecondOrderPerception


@dataclass
class NetworkConfig:
    """Configuration for the ReCoN network."""
    # Timing
    tick_duration: float = 0.1  # Simulated time per tick

    # Coherence
    coherence_learning_rate: float = 0.1
    coherence_momentum: float = 0.9
    conflict_threshold: float = 0.3

    # Attention
    attention_decay: float = 0.1
    salience_threshold: float = 0.3

    # Message passing
    max_message_history: int = 1000
    message_ttl: int = 3

    # Processing
    max_iterations_per_tick: int = 5
    auto_coherence_maximize: bool = True


class ReCoNNetwork:
    """
    The main ReCoN network class.

    Implements distributed coherence maximization through:
    1. Message passing between nodes
    2. Constraint satisfaction
    3. Attention-driven processing
    4. Second-order self-modeling

    Usage:
        network = ReCoNNetwork()
        node1 = network.add_node("perception", NodeType.PERCEPTUAL)
        node2 = network.add_node("concept", NodeType.CONCEPTUAL)
        network.connect(node1, node2)
        network.add_constraint(Constraint(node_ids=[node1.id, node2.id]))

        for _ in range(100):
            network.tick()

        print(network.get_consciousness_state())
    """

    def __init__(self, config: Optional[NetworkConfig] = None):
        self.config = config or NetworkConfig()
        self.id = str(uuid4())[:8]

        # Core components
        self.nodes: Dict[str, Node] = {}
        self.constraints: List[Constraint] = []

        # Communication
        self.message_bus = MessageBus(self.config.max_message_history)

        # Coherence
        self.coherence_engine = CoherenceEngine(
            learning_rate=self.config.coherence_learning_rate,
            momentum=self.config.coherence_momentum,
            conflict_threshold=self.config.conflict_threshold
        )
        self.coherence_optimizer = CoherenceOptimizer(self.coherence_engine)

        # Attention
        self.conflict_detector = ConflictDetector(
            conflict_threshold=self.config.conflict_threshold
        )
        self.attention_schema = AttentionSchema(
            self.conflict_detector,
            attention_decay=self.config.attention_decay,
            salience_threshold=self.config.salience_threshold
        )

        # Second-order perception
        self.second_order = SecondOrderPerception(self.attention_schema)

        # State
        self.current_time: float = 0.0
        self.tick_count: int = 0
        self.current_metrics: Optional[CoherenceMetrics] = None

        # History
        self.metrics_history: List[CoherenceMetrics] = []
        self.event_log: List[Dict] = []

    def add_node(
        self,
        name: str,
        node_type: NodeType = NodeType.CONCEPTUAL,
        initial_beliefs: Optional[Dict[str, Tuple]] = None
    ) -> Node:
        """
        Add a node to the network.

        Args:
            name: Human-readable name
            node_type: Type of node (perceptual, conceptual, etc.)
            initial_beliefs: Dict of {key: (content, confidence)}

        Returns:
            The created node
        """
        representation = Representation(name=name)
        if initial_beliefs:
            for key, (content, confidence) in initial_beliefs.items():
                representation.add_belief(key, Belief(
                    content=content,
                    confidence=confidence,
                    timestamp=self.current_time
                ))

        node = Node(name, node_type, representation)
        self.nodes[node.id] = node
        self.message_bus.register_node(node.id)

        self._log_event("node_added", {"node_id": node.id, "name": name, "type": node_type.value})

        return node

    def remove_node(self, node_id: str):
        """Remove a node from the network."""
        if node_id in self.nodes:
            # Remove connections
            for other_node in self.nodes.values():
                if node_id in other_node.connections:
                    del other_node.connections[node_id]

            # Remove from constraints
            self.constraints = [c for c in self.constraints if node_id not in c.node_ids]

            del self.nodes[node_id]
            self._log_event("node_removed", {"node_id": node_id})

    def connect(
        self,
        node_a: Node,
        node_b: Node,
        weight: float = 1.0,
        bidirectional: bool = True
    ):
        """Connect two nodes."""
        node_a.connect(node_b, weight, bidirectional)
        self._log_event("nodes_connected", {
            "node_a": node_a.id,
            "node_b": node_b.id,
            "weight": weight
        })

    def add_constraint(self, constraint: Constraint):
        """Add a constraint to the network."""
        self.constraints.append(constraint)
        for node_id in constraint.node_ids:
            if node_id in self.nodes:
                self.nodes[node_id].add_constraint(constraint)
        self._log_event("constraint_added", {
            "constraint_id": constraint.id,
            "type": constraint.constraint_type,
            "nodes": constraint.node_ids
        })

    def tick(self) -> CoherenceMetrics:
        """
        Run one tick of the network simulation.

        A tick consists of:
        1. Process incoming messages
        2. Update node activations
        3. Compute coherence metrics
        4. Run coherence maximization
        5. Update attention
        6. Update second-order perception
        7. Generate new messages

        Returns:
            Current coherence metrics
        """
        self.tick_count += 1
        self.current_time += self.config.tick_duration

        # 1. Process messages
        self._process_messages()

        # 2. Update activations
        self._update_activations()

        # 3. Compute metrics
        self.current_metrics = self.coherence_engine.compute_metrics(
            self.nodes, self.constraints
        )

        # 4. Coherence maximization
        if self.config.auto_coherence_maximize:
            self.coherence_engine.maximize_coherence(
                self.nodes,
                self.constraints,
                iterations=self.config.max_iterations_per_tick
            )

        # 5. Update attention
        self.attention_schema.update(
            self.nodes,
            self.current_metrics,
            self.current_time
        )

        # 6. Update second-order perception
        self.second_order.update(
            self.nodes,
            self.current_metrics,
            self.current_time
        )

        # 7. Generate new messages based on conflicts
        self._generate_messages()

        # Record state
        for node in self.nodes.values():
            node.record_state(self.current_time)

        self.metrics_history.append(self.current_metrics)
        if len(self.metrics_history) > 1000:
            self.metrics_history.pop(0)

        return self.current_metrics

    def _process_messages(self):
        """Process all pending messages in the network."""
        for node_id, node in self.nodes.items():
            messages = self.message_bus.receive(node_id)
            for message in messages:
                node.receive_message(message)

            responses = node.process_messages(self.current_time)
            for response in responses:
                self.message_bus.send(response, node.connections)

    def _update_activations(self):
        """Update activation levels of all nodes."""
        # Compute input signals based on connected nodes and attention
        attention_map = self.attention_schema.get_attention_map()

        for node_id, node in self.nodes.items():
            # Input from connections
            connection_input = 0.0
            for connected_id, weight in node.connections.items():
                if connected_id in self.nodes:
                    connection_input += self.nodes[connected_id].activation * weight

            # Input from attention
            attention_input = attention_map.get(node_id, 0) * 0.5

            # Total input
            total_input = connection_input * 0.3 + attention_input

            node.update_activation(total_input)

    def _generate_messages(self):
        """Generate messages based on current state."""
        # Nodes with high activation send requests for confirmation
        for node in self.nodes.values():
            if node.activation > 0.5 and node.representation.beliefs:
                # Pick a belief to seek confirmation for
                belief = max(
                    node.representation.beliefs.values(),
                    key=lambda b: b.confidence * (1 - b.coherence_score)
                )

                request = RequestMessage(
                    source_id=node.id,
                    belief=belief,
                    timestamp=self.current_time,
                    priority=node.activation
                )

                self.message_bus.send(request, node.connections)

    def _log_event(self, event_type: str, data: Dict):
        """Log an event."""
        self.event_log.append({
            'time': self.current_time,
            'tick': self.tick_count,
            'type': event_type,
            'data': data
        })
        if len(self.event_log) > 1000:
            self.event_log.pop(0)

    def run(self, ticks: int = 100) -> List[CoherenceMetrics]:
        """Run the network for multiple ticks."""
        metrics_list = []
        for _ in range(ticks):
            metrics = self.tick()
            metrics_list.append(metrics)
        return metrics_list

    def inject_percept(
        self,
        node_id: str,
        belief_key: str,
        content: any,
        confidence: float = 0.8
    ):
        """
        Inject a percept (sensory input) into a node.

        This simulates external input to the system.
        """
        if node_id not in self.nodes:
            return

        node = self.nodes[node_id]
        belief = Belief(
            content=content,
            confidence=confidence,
            timestamp=self.current_time
        )
        node.representation.add_belief(belief_key, belief)
        node.activation = min(1.0, node.activation + 0.5)
        node.representation.salience = max(node.representation.salience, 0.7)

        self._log_event("percept_injected", {
            "node_id": node_id,
            "belief_key": belief_key,
            "content": str(content)
        })

    def get_consciousness_state(self) -> Dict:
        """
        Get the current "consciousness state" of the network.

        This aggregates:
        - Coherence metrics
        - Attention state
        - Second-order perception
        - Active conflicts
        """
        return {
            'is_aware': self.second_order.is_aware(),
            'awareness_report': self.second_order.get_awareness_report(),
            'coherence': self.current_metrics.to_dict() if self.current_metrics else {},
            'attention': self.attention_schema.state.to_dict(),
            'second_order': self.second_order.self_model,
            'active_conflicts': len(self.conflict_detector.active_conflicts),
            'node_count': len(self.nodes),
            'tick': self.tick_count,
            'time': self.current_time
        }

    def get_node_states(self) -> Dict[str, Dict]:
        """Get current state of all nodes."""
        return {
            node_id: {
                'name': node.name,
                'type': node.node_type.value,
                'activation': node.activation,
                'energy': node.energy,
                'beliefs': {k: (v.content, v.confidence) for k, v in node.representation.beliefs.items()},
                'connections': list(node.connections.keys()),
                'meta': node.get_meta_representation()
            }
            for node_id, node in self.nodes.items()
        }

    def visualize_text(self) -> str:
        """Generate a text visualization of the network."""
        lines = ["=" * 60, f"ReCoN Network (tick {self.tick_count})", "=" * 60]

        # Coherence
        if self.current_metrics:
            lines.append(f"\nCoherence: {self.current_metrics.overall():.3f}")
            lines.append(f"  Local: {self.current_metrics.local_coherence:.3f}")
            lines.append(f"  Pairwise: {self.current_metrics.pairwise_coherence:.3f}")
            lines.append(f"  Global: {self.current_metrics.global_coherence:.3f}")
            lines.append(f"  Conflicts: {self.current_metrics.conflict_count}")

        # Attention
        lines.append(f"\nAttention: {self.attention_schema.state.focus_node_id}")
        lines.append(f"  Reason: {self.attention_schema.state.focus_reason}")

        # Awareness
        lines.append(f"\nAwareness: {'YES' if self.second_order.is_aware() else 'NO'}")

        # Nodes
        lines.append(f"\nNodes ({len(self.nodes)}):")
        for node in self.nodes.values():
            attn = self.attention_schema.attention_weights.get(node.id, 0)
            lines.append(f"  [{node.name}] act={node.activation:.2f} attn={attn:.2f} beliefs={len(node.representation.beliefs)}")

        lines.append("=" * 60)
        return "\n".join(lines)

    def __repr__(self):
        return f"ReCoNNetwork(nodes={len(self.nodes)}, tick={self.tick_count})"
