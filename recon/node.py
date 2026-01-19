"""
Node: Representational units in the ReCoN network.

Each node represents a mental model or representation that can:
- Hold beliefs with associated confidence
- Send/receive messages to/from other nodes
- Participate in coherence maximization
- Track its own representational state (second-order perception)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
from enum import Enum
import numpy as np
from uuid import uuid4


class NodeType(Enum):
    """Types of representational nodes."""
    PERCEPTUAL = "perceptual"      # Sensory input processing
    CONCEPTUAL = "conceptual"       # Abstract concepts
    MOTOR = "motor"                 # Action representations
    MEMORY = "memory"               # Stored experiences
    SELF_MODEL = "self_model"       # Meta-representational (second-order)
    GOAL = "goal"                   # Motivational states
    PREDICTIVE = "predictive"       # Predictions about world state


@dataclass
class Belief:
    """
    A belief held by a node with associated metadata.

    Beliefs are the content of representations - what a node
    "thinks" about some aspect of the world or itself.
    """
    content: Any                    # The actual belief content
    confidence: float = 0.5         # Confidence level [0, 1]
    timestamp: float = 0.0          # When belief was formed/updated
    source_nodes: Set[str] = field(default_factory=set)  # Contributing nodes
    coherence_score: float = 0.0    # How well it fits with other beliefs

    def __post_init__(self):
        self.confidence = np.clip(self.confidence, 0.0, 1.0)

    def update(self, new_content: Any, new_confidence: float, timestamp: float):
        """Update belief with new information."""
        # Bayesian-ish update: blend old and new based on confidences
        total_weight = self.confidence + new_confidence
        if total_weight > 0:
            blend_factor = new_confidence / total_weight
            if isinstance(self.content, (int, float)) and isinstance(new_content, (int, float)):
                self.content = (1 - blend_factor) * self.content + blend_factor * new_content
            else:
                # For non-numeric, take higher confidence
                if new_confidence > self.confidence:
                    self.content = new_content
            self.confidence = min(1.0, (self.confidence + new_confidence) / 2 + 0.1)
        self.timestamp = timestamp


@dataclass
class Representation:
    """
    A structured representation combining multiple beliefs.

    Representations are coherent bundles of beliefs that together
    describe some aspect of the world or internal state.
    """
    name: str
    beliefs: Dict[str, Belief] = field(default_factory=dict)
    active: bool = True
    salience: float = 0.5  # How attention-grabbing this representation is

    def add_belief(self, key: str, belief: Belief):
        """Add or update a belief in this representation."""
        self.beliefs[key] = belief

    def get_belief(self, key: str) -> Optional[Belief]:
        """Retrieve a specific belief."""
        return self.beliefs.get(key)

    def compute_internal_coherence(self) -> float:
        """Compute coherence among beliefs within this representation."""
        if len(self.beliefs) < 2:
            return 1.0

        scores = [b.coherence_score for b in self.beliefs.values()]
        return float(np.mean(scores)) if scores else 0.5

    def to_vector(self) -> np.ndarray:
        """Convert representation to vector for similarity computation."""
        values = []
        for belief in self.beliefs.values():
            if isinstance(belief.content, (int, float)):
                values.extend([belief.content, belief.confidence])
            elif isinstance(belief.content, (list, np.ndarray)):
                values.extend(list(belief.content))
                values.append(belief.confidence)
            else:
                # Hash non-numeric content
                values.append(hash(str(belief.content)) % 1000 / 1000)
                values.append(belief.confidence)
        return np.array(values) if values else np.array([0.0])


class Node:
    """
    A node in the ReCoN network representing a mental model.

    Nodes participate in distributed coherence maximization through:
    - Maintaining beliefs about their domain
    - Sending requests for confirmation to connected nodes
    - Receiving and integrating confirmations/conflicts
    - Updating beliefs to maximize global coherence
    """

    def __init__(
        self,
        name: str,
        node_type: NodeType = NodeType.CONCEPTUAL,
        initial_representation: Optional[Representation] = None
    ):
        self.id = str(uuid4())[:8]
        self.name = name
        self.node_type = node_type

        # Core state
        self.representation = initial_representation or Representation(name=name)
        self.activation: float = 0.0  # Current activation level [0, 1]
        self.energy: float = 1.0      # Available processing energy

        # Connectivity
        self.connections: Dict[str, float] = {}  # node_id -> connection_weight
        self.constraints: Dict[str, 'Constraint'] = {}  # Constraints with other nodes

        # Message buffers
        self.inbox: List[Any] = []  # Incoming messages
        self.outbox: List[Any] = []  # Outgoing messages

        # History for second-order perception
        self.state_history: List[Dict] = []
        self.max_history = 100

        # Meta-state (for self-model nodes)
        self.is_aware_of_self = node_type == NodeType.SELF_MODEL
        self.observed_nodes: Set[str] = set()

    def connect(self, other_node: 'Node', weight: float = 1.0, bidirectional: bool = True):
        """Establish connection with another node."""
        self.connections[other_node.id] = weight
        if bidirectional:
            other_node.connections[self.id] = weight

    def add_constraint(self, constraint: 'Constraint'):
        """Add a coherence constraint involving this node."""
        self.constraints[constraint.id] = constraint

    def receive_message(self, message: Any):
        """Receive a message into the inbox."""
        self.inbox.append(message)

    def send_message(self, message: Any):
        """Queue a message for sending."""
        self.outbox.append(message)

    def process_messages(self, timestamp: float) -> List[Any]:
        """Process all messages in inbox and generate responses."""
        responses = []
        for message in self.inbox:
            response = self._handle_message(message, timestamp)
            if response:
                responses.append(response)
        self.inbox.clear()
        return responses

    def _handle_message(self, message: Any, timestamp: float) -> Optional[Any]:
        """Handle a single message and potentially generate response."""
        from .message import RequestMessage, ConfirmationMessage, MessageType

        if isinstance(message, RequestMessage):
            # Another node is requesting confirmation of a belief
            compatibility = self._compute_compatibility(message.belief)
            return ConfirmationMessage(
                source_id=self.id,
                target_id=message.source_id,
                original_request_id=message.id,
                compatibility_score=compatibility,
                counter_belief=self._get_relevant_belief(message.belief),
                timestamp=timestamp
            )
        elif isinstance(message, ConfirmationMessage):
            # Received confirmation/conflict from another node
            self._integrate_confirmation(message, timestamp)
            return None
        return None

    def _compute_compatibility(self, other_belief: Belief) -> float:
        """Compute how compatible another belief is with our representations."""
        if not self.representation.beliefs:
            return 0.5  # Neutral if we have no beliefs

        # Find most relevant belief
        best_match = 0.5
        for belief in self.representation.beliefs.values():
            if isinstance(belief.content, (int, float)) and isinstance(other_belief.content, (int, float)):
                # Numeric comparison
                diff = abs(belief.content - other_belief.content)
                max_val = max(abs(belief.content), abs(other_belief.content), 1)
                similarity = 1 - min(diff / max_val, 1)
                match_score = similarity * min(belief.confidence, other_belief.confidence)
            else:
                # Semantic comparison (simplified)
                match_score = 1.0 if belief.content == other_belief.content else 0.0
            best_match = max(best_match, match_score)
        return best_match

    def _get_relevant_belief(self, query_belief: Belief) -> Optional[Belief]:
        """Get the most relevant belief to respond with."""
        if not self.representation.beliefs:
            return None
        # Return highest confidence belief
        return max(self.representation.beliefs.values(), key=lambda b: b.confidence)

    def _integrate_confirmation(self, confirmation: Any, timestamp: float):
        """Integrate a confirmation message into our beliefs."""
        if confirmation.counter_belief:
            # Update our beliefs based on confirmation
            for belief in self.representation.beliefs.values():
                # Adjust coherence score based on compatibility
                belief.coherence_score = (
                    0.7 * belief.coherence_score +
                    0.3 * confirmation.compatibility_score
                )
                belief.source_nodes.add(confirmation.source_id)

    def update_activation(self, input_signal: float = 0.0, decay: float = 0.1):
        """Update node activation based on inputs and decay."""
        # Activation dynamics (simplified neural activation)
        self.activation = np.clip(
            self.activation * (1 - decay) + input_signal,
            0.0, 1.0
        )
        # Energy replenishes slowly
        self.energy = min(1.0, self.energy + 0.05)

    def record_state(self, timestamp: float):
        """Record current state for history (enables second-order perception)."""
        state = {
            'timestamp': timestamp,
            'activation': self.activation,
            'energy': self.energy,
            'beliefs': {k: (v.content, v.confidence) for k, v in self.representation.beliefs.items()},
            'coherence': self.representation.compute_internal_coherence()
        }
        self.state_history.append(state)
        if len(self.state_history) > self.max_history:
            self.state_history.pop(0)

    def get_meta_representation(self) -> Dict:
        """
        Generate meta-representation of this node's state.
        This is the basis for second-order perception - awareness of awareness.
        """
        return {
            'id': self.id,
            'name': self.name,
            'type': self.node_type.value,
            'activation': self.activation,
            'belief_count': len(self.representation.beliefs),
            'avg_confidence': np.mean([b.confidence for b in self.representation.beliefs.values()]) if self.representation.beliefs else 0,
            'coherence': self.representation.compute_internal_coherence(),
            'connection_count': len(self.connections),
            'recent_states': len(self.state_history)
        }

    def __repr__(self):
        return f"Node({self.name}, type={self.node_type.value}, activation={self.activation:.2f})"


@dataclass
class Constraint:
    """
    A constraint between nodes that must be satisfied for coherence.

    Constraints encode relationships like:
    - Compatibility (beliefs should be similar)
    - Exclusion (beliefs should differ)
    - Implication (if A then B)
    - Temporal (B should follow A)
    """
    id: str = field(default_factory=lambda: str(uuid4())[:8])
    node_ids: List[str] = field(default_factory=list)
    constraint_type: str = "compatibility"  # compatibility, exclusion, implication
    weight: float = 1.0

    def evaluate(self, nodes: Dict[str, Node]) -> float:
        """
        Evaluate how well this constraint is satisfied.
        Returns value in [0, 1] where 1 = fully satisfied.
        """
        relevant_nodes = [nodes[nid] for nid in self.node_ids if nid in nodes]
        if len(relevant_nodes) < 2:
            return 1.0  # Trivially satisfied

        if self.constraint_type == "compatibility":
            # Nodes should have similar beliefs
            vectors = [n.representation.to_vector() for n in relevant_nodes]
            # Pad to same length
            max_len = max(len(v) for v in vectors)
            vectors = [np.pad(v, (0, max_len - len(v))) for v in vectors]
            # Compute average cosine similarity
            similarities = []
            for i in range(len(vectors)):
                for j in range(i + 1, len(vectors)):
                    norm_i = np.linalg.norm(vectors[i])
                    norm_j = np.linalg.norm(vectors[j])
                    if norm_i > 0 and norm_j > 0:
                        sim = np.dot(vectors[i], vectors[j]) / (norm_i * norm_j)
                        similarities.append((sim + 1) / 2)  # Map to [0, 1]
            return float(np.mean(similarities)) if similarities else 0.5

        elif self.constraint_type == "exclusion":
            # Nodes should have different beliefs
            return 1.0 - self.evaluate_as("compatibility", nodes)

        return 0.5  # Unknown constraint type

    def evaluate_as(self, ctype: str, nodes: Dict[str, Node]) -> float:
        """Helper to evaluate with different constraint type."""
        old_type = self.constraint_type
        self.constraint_type = ctype
        result = self.evaluate(nodes)
        self.constraint_type = old_type
        return result
