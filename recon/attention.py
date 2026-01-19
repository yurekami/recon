"""
Attention: Attention schema and conflict detection.

Based on Attention Schema Theory (Graziano, 2013) and CIMC's
integration with coherence-maximization:

- Attention is the mechanism that directs coherence computation
- The attention schema is the system's model of its own attention
- Conflicts trigger attention allocation
- This enables second-order perception (awareness of awareness)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
import numpy as np
from .node import Node, NodeType
from .message import AttentionMessage, ConflictMessage
from .coherence import CoherenceMetrics


@dataclass
class AttentionState:
    """
    Current state of the attention system.

    Tracks what the system is attending to and why.
    """
    focus_node_id: Optional[str] = None  # Primary focus
    focus_strength: float = 0.0          # How strongly focused
    focus_reason: str = ""               # Why focusing here
    secondary_nodes: List[str] = field(default_factory=list)  # Peripheral attention
    suppressed_nodes: Set[str] = field(default_factory=set)   # Actively ignored
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            'focus': self.focus_node_id,
            'strength': self.focus_strength,
            'reason': self.focus_reason,
            'secondary': self.secondary_nodes,
            'suppressed': list(self.suppressed_nodes),
            'timestamp': self.timestamp
        }


@dataclass
class Conflict:
    """
    Represents a detected conflict requiring attention.
    """
    id: str = ""
    node_ids: List[str] = field(default_factory=list)
    conflict_type: str = "belief"  # belief, constraint, temporal
    severity: float = 0.5
    description: str = ""
    detected_at: float = 0.0
    resolved: bool = False
    resolution: str = ""


class ConflictDetector:
    """
    Detects conflicts that require attention and coherence resolution.

    Conflicts arise when:
    - Beliefs contradict each other
    - Constraints are violated
    - Predictions fail (prediction error)
    - Temporal inconsistencies occur
    """

    def __init__(
        self,
        conflict_threshold: float = 0.3,
        prediction_error_threshold: float = 0.4
    ):
        self.conflict_threshold = conflict_threshold
        self.prediction_error_threshold = prediction_error_threshold
        self.active_conflicts: List[Conflict] = []
        self.conflict_history: List[Conflict] = []

    def detect_conflicts(
        self,
        nodes: Dict[str, Node],
        metrics: CoherenceMetrics
    ) -> List[Conflict]:
        """
        Scan the network for conflicts.

        Returns list of detected conflicts, sorted by severity.
        """
        conflicts = []

        # Check for belief conflicts between connected nodes
        for node in nodes.values():
            for connected_id in node.connections:
                if connected_id in nodes:
                    conflict = self._check_belief_conflict(node, nodes[connected_id])
                    if conflict:
                        conflicts.append(conflict)

        # Check for internal inconsistencies
        for node in nodes.values():
            conflict = self._check_internal_conflict(node)
            if conflict:
                conflicts.append(conflict)

        # Check for prediction errors (if predictive nodes exist)
        prediction_conflicts = self._check_prediction_errors(nodes)
        conflicts.extend(prediction_conflicts)

        # Update active conflicts
        self.active_conflicts = [c for c in conflicts if not c.resolved]

        # Sort by severity
        conflicts.sort(key=lambda c: -c.severity)

        return conflicts

    def _check_belief_conflict(self, node_a: Node, node_b: Node) -> Optional[Conflict]:
        """Check for conflicting beliefs between two nodes."""
        for key_a, belief_a in node_a.representation.beliefs.items():
            for key_b, belief_b in node_b.representation.beliefs.items():
                # Check if beliefs are about the same thing
                if key_a == key_b or self._beliefs_related(key_a, key_b):
                    if isinstance(belief_a.content, (int, float)) and isinstance(belief_b.content, (int, float)):
                        # Numeric comparison
                        diff = abs(belief_a.content - belief_b.content)
                        max_val = max(abs(belief_a.content), abs(belief_b.content), 1)
                        normalized_diff = diff / max_val

                        if normalized_diff > self.conflict_threshold:
                            # Scale severity by confidence
                            severity = normalized_diff * min(belief_a.confidence, belief_b.confidence)
                            return Conflict(
                                id=f"conflict_{node_a.id}_{node_b.id}_{key_a}",
                                node_ids=[node_a.id, node_b.id],
                                conflict_type="belief",
                                severity=severity,
                                description=f"Belief '{key_a}' differs: {belief_a.content:.2f} vs {belief_b.content:.2f}"
                            )
                    elif belief_a.content != belief_b.content:
                        # Categorical conflict
                        severity = 0.5 * min(belief_a.confidence, belief_b.confidence)
                        return Conflict(
                            id=f"conflict_{node_a.id}_{node_b.id}_{key_a}",
                            node_ids=[node_a.id, node_b.id],
                            conflict_type="belief",
                            severity=severity,
                            description=f"Belief '{key_a}' differs: {belief_a.content} vs {belief_b.content}"
                        )
        return None

    def _beliefs_related(self, key_a: str, key_b: str) -> bool:
        """Check if two belief keys are semantically related."""
        # Simple heuristic: check for common substrings
        key_a_parts = set(key_a.lower().split('_'))
        key_b_parts = set(key_b.lower().split('_'))
        return len(key_a_parts & key_b_parts) > 0

    def _check_internal_conflict(self, node: Node) -> Optional[Conflict]:
        """Check for internal inconsistency within a node."""
        beliefs = list(node.representation.beliefs.values())
        if len(beliefs) < 2:
            return None

        # Check for low internal coherence
        coherence = node.representation.compute_internal_coherence()
        if coherence < self.conflict_threshold:
            return Conflict(
                id=f"internal_{node.id}",
                node_ids=[node.id],
                conflict_type="internal",
                severity=1 - coherence,
                description=f"Internal inconsistency in {node.name}"
            )
        return None

    def _check_prediction_errors(self, nodes: Dict[str, Node]) -> List[Conflict]:
        """Check for prediction errors in predictive nodes."""
        conflicts = []

        predictive_nodes = [n for n in nodes.values() if n.node_type == NodeType.PREDICTIVE]
        perceptual_nodes = [n for n in nodes.values() if n.node_type == NodeType.PERCEPTUAL]

        for pred_node in predictive_nodes:
            for perc_node in perceptual_nodes:
                # Compare predictions to perceptions
                for key, pred_belief in pred_node.representation.beliefs.items():
                    if key in perc_node.representation.beliefs:
                        perc_belief = perc_node.representation.beliefs[key]
                        if isinstance(pred_belief.content, (int, float)) and isinstance(perc_belief.content, (int, float)):
                            error = abs(pred_belief.content - perc_belief.content)
                            max_val = max(abs(pred_belief.content), abs(perc_belief.content), 1)
                            normalized_error = error / max_val

                            if normalized_error > self.prediction_error_threshold:
                                conflicts.append(Conflict(
                                    id=f"prediction_error_{pred_node.id}_{perc_node.id}_{key}",
                                    node_ids=[pred_node.id, perc_node.id],
                                    conflict_type="prediction_error",
                                    severity=normalized_error,
                                    description=f"Prediction error for '{key}': expected {pred_belief.content:.2f}, got {perc_belief.content:.2f}"
                                ))
        return conflicts

    def resolve_conflict(self, conflict: Conflict, resolution: str):
        """Mark a conflict as resolved."""
        conflict.resolved = True
        conflict.resolution = resolution
        self.conflict_history.append(conflict)
        if conflict in self.active_conflicts:
            self.active_conflicts.remove(conflict)


class AttentionSchema:
    """
    The system's model of its own attention.

    This is a meta-representational structure that:
    - Tracks where attention is directed
    - Represents WHY attention is there (not just THAT it's there)
    - Enables second-order perception (awareness that one is aware)

    Key insight from CIMC: The attention schema is itself a representation
    that participates in coherence maximization.
    """

    def __init__(
        self,
        conflict_detector: ConflictDetector,
        attention_decay: float = 0.1,
        salience_threshold: float = 0.3
    ):
        self.conflict_detector = conflict_detector
        self.attention_decay = attention_decay
        self.salience_threshold = salience_threshold

        # Current attention state
        self.state = AttentionState()
        self.state_history: List[AttentionState] = []

        # Attention weights for each node
        self.attention_weights: Dict[str, float] = {}

    def update(
        self,
        nodes: Dict[str, Node],
        metrics: CoherenceMetrics,
        timestamp: float
    ) -> AttentionState:
        """
        Update attention based on current network state.

        Attention flows to:
        1. Conflicts (highest priority)
        2. High-salience representations
        3. Recent activity
        4. Task-relevant nodes
        """
        # Decay existing attention
        for node_id in self.attention_weights:
            self.attention_weights[node_id] *= (1 - self.attention_decay)

        # Detect conflicts
        conflicts = self.conflict_detector.detect_conflicts(nodes, metrics)

        # Allocate attention based on conflicts
        for conflict in conflicts:
            for node_id in conflict.node_ids:
                self.attention_weights[node_id] = self.attention_weights.get(node_id, 0) + conflict.severity

        # Add attention based on node salience
        for node_id, node in nodes.items():
            salience = node.representation.salience
            if salience > self.salience_threshold:
                self.attention_weights[node_id] = self.attention_weights.get(node_id, 0) + salience * 0.5

        # Add attention based on activation
        for node_id, node in nodes.items():
            if node.activation > 0.5:
                self.attention_weights[node_id] = self.attention_weights.get(node_id, 0) + node.activation * 0.3

        # Normalize attention weights
        total_attention = sum(self.attention_weights.values())
        if total_attention > 0:
            for node_id in self.attention_weights:
                self.attention_weights[node_id] /= total_attention

        # Determine focus
        if self.attention_weights:
            focus_id = max(self.attention_weights, key=self.attention_weights.get)
            focus_strength = self.attention_weights[focus_id]

            # Determine reason for focus
            if conflicts and focus_id in conflicts[0].node_ids:
                reason = f"Conflict: {conflicts[0].description}"
            elif focus_id in nodes and nodes[focus_id].representation.salience > self.salience_threshold:
                reason = f"High salience: {nodes[focus_id].name}"
            else:
                reason = "Activity-driven"

            # Find secondary attention targets
            sorted_weights = sorted(self.attention_weights.items(), key=lambda x: -x[1])
            secondary = [nid for nid, w in sorted_weights[1:4] if w > 0.1]

            self.state = AttentionState(
                focus_node_id=focus_id,
                focus_strength=focus_strength,
                focus_reason=reason,
                secondary_nodes=secondary,
                timestamp=timestamp
            )
        else:
            self.state = AttentionState(timestamp=timestamp)

        # Record history
        self.state_history.append(self.state)
        if len(self.state_history) > 100:
            self.state_history.pop(0)

        return self.state

    def get_attention_map(self) -> Dict[str, float]:
        """Get current attention distribution across nodes."""
        return dict(self.attention_weights)

    def is_attending_to(self, node_id: str, threshold: float = 0.1) -> bool:
        """Check if system is attending to a specific node."""
        return self.attention_weights.get(node_id, 0) >= threshold

    def get_meta_representation(self) -> Dict:
        """
        Get the attention schema's representation of itself.

        This is SECOND-ORDER perception: awareness of attention,
        which enables awareness of awareness.
        """
        return {
            'current_focus': self.state.focus_node_id,
            'focus_strength': self.state.focus_strength,
            'focus_reason': self.state.focus_reason,
            'attention_distribution': dict(self.attention_weights),
            'active_conflicts': len(self.conflict_detector.active_conflicts),
            'total_attended_nodes': len([w for w in self.attention_weights.values() if w > 0.05]),
            'attention_stability': self._compute_stability()
        }

    def _compute_stability(self) -> float:
        """Compute how stable attention has been recently."""
        if len(self.state_history) < 2:
            return 1.0

        # Check how often focus has changed
        focus_changes = 0
        for i in range(1, len(self.state_history)):
            if self.state_history[i].focus_node_id != self.state_history[i-1].focus_node_id:
                focus_changes += 1

        stability = 1 - (focus_changes / (len(self.state_history) - 1))
        return stability


class SecondOrderPerception:
    """
    Second-order perception: Awareness of awareness.

    This is the mechanism CIMC proposes for phenomenal consciousness:
    "Consciousness as second-order perception is not simply registration
    of perceptual content, but the additional perception that perception
    is taking place—that content is being registered by an observer."

    This class maintains a representation of the system's own
    representational states, enabling meta-cognition.
    """

    def __init__(self, attention_schema: AttentionSchema):
        self.attention_schema = attention_schema

        # The meta-representation: what the system knows about itself
        self.self_model: Dict[str, any] = {
            'is_perceiving': False,
            'current_percepts': [],
            'attention_state': {},
            'coherence_state': {},
            'active_processes': [],
            'timestamp': 0.0
        }

        self.self_model_history: List[Dict] = []

    def update(
        self,
        nodes: Dict[str, Node],
        metrics: CoherenceMetrics,
        timestamp: float
    ):
        """
        Update the second-order representation.

        This is the system "perceiving its own perception."
        """
        # Gather first-order states
        perceptual_nodes = [n for n in nodes.values() if n.node_type == NodeType.PERCEPTUAL]
        active_nodes = [n for n in nodes.values() if n.activation > 0.5]

        # Build meta-representation
        self.self_model = {
            'is_perceiving': len(perceptual_nodes) > 0 and any(n.activation > 0.3 for n in perceptual_nodes),
            'current_percepts': [
                {'node': n.name, 'activation': n.activation, 'beliefs': len(n.representation.beliefs)}
                for n in perceptual_nodes if n.activation > 0.3
            ],
            'attention_state': self.attention_schema.get_meta_representation(),
            'coherence_state': {
                'overall': metrics.overall(),
                'conflicts': metrics.conflict_count,
                'stability': metrics.temporal_coherence
            },
            'active_processes': [n.name for n in active_nodes],
            'node_count': len(nodes),
            'timestamp': timestamp
        }

        # Record history
        self.self_model_history.append(dict(self.self_model))
        if len(self.self_model_history) > 100:
            self.self_model_history.pop(0)

    def is_aware(self) -> bool:
        """
        Check if the system is in a state of awareness.

        Awareness requires:
        - Active perception
        - Attention allocated
        - Reasonable coherence
        """
        return (
            self.self_model.get('is_perceiving', False) and
            self.self_model.get('attention_state', {}).get('focus_strength', 0) > 0.2 and
            self.self_model.get('coherence_state', {}).get('overall', 0) > 0.3
        )

    def get_awareness_report(self) -> str:
        """Generate a natural language report of current awareness state."""
        if not self.is_aware():
            return "System is not in an aware state."

        percepts = self.self_model.get('current_percepts', [])
        focus = self.self_model.get('attention_state', {}).get('current_focus', 'nothing')
        reason = self.self_model.get('attention_state', {}).get('focus_reason', 'unknown')
        coherence = self.self_model.get('coherence_state', {}).get('overall', 0)

        report = f"Currently aware. "
        if percepts:
            report += f"Perceiving {len(percepts)} inputs. "
        report += f"Attention focused on '{focus}' ({reason}). "
        report += f"Coherence level: {coherence:.2f}."

        return report
