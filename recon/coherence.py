"""
Coherence: The engine for coherence maximization.

Coherence maximization is the core mechanism proposed by CIMC:
- Consciousness functions as a coherence-maximizing pattern
- Minimizes constraint violations across mental representations
- Observable as the "cortical conductor" orchestrating processing

This module implements:
- Coherence metrics (measuring current coherence)
- Coherence optimization (maximizing coherence through updates)
- Constraint satisfaction dynamics
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np
from .node import Node, Constraint, Belief


@dataclass
class CoherenceMetrics:
    """
    Metrics for measuring coherence in the network.

    Coherence is multi-dimensional:
    - Local: Within a single node's beliefs
    - Pairwise: Between connected nodes
    - Global: Across the entire network
    - Temporal: Consistency over time
    """
    local_coherence: float = 0.0      # Average within-node coherence
    pairwise_coherence: float = 0.0   # Average between-node coherence
    global_coherence: float = 0.0     # Overall network coherence
    temporal_coherence: float = 0.0   # Stability over time
    constraint_satisfaction: float = 0.0  # How well constraints are met
    conflict_count: int = 0           # Number of active conflicts

    def overall(self) -> float:
        """Compute weighted overall coherence score."""
        weights = {
            'local': 0.2,
            'pairwise': 0.25,
            'global': 0.3,
            'temporal': 0.1,
            'constraint': 0.15
        }
        return (
            weights['local'] * self.local_coherence +
            weights['pairwise'] * self.pairwise_coherence +
            weights['global'] * self.global_coherence +
            weights['temporal'] * self.temporal_coherence +
            weights['constraint'] * self.constraint_satisfaction
        )

    def to_dict(self) -> dict:
        return {
            'local_coherence': self.local_coherence,
            'pairwise_coherence': self.pairwise_coherence,
            'global_coherence': self.global_coherence,
            'temporal_coherence': self.temporal_coherence,
            'constraint_satisfaction': self.constraint_satisfaction,
            'conflict_count': self.conflict_count,
            'overall': self.overall()
        }


class CoherenceEngine:
    """
    The coherence maximization engine.

    Implements the core CIMC hypothesis: consciousness emerges from
    the process of maximizing coherence across distributed representations.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        conflict_threshold: float = 0.3
    ):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.conflict_threshold = conflict_threshold

        # State tracking
        self.metrics_history: List[CoherenceMetrics] = []
        self.previous_gradients: Dict[str, np.ndarray] = {}

    def compute_metrics(
        self,
        nodes: Dict[str, Node],
        constraints: List[Constraint]
    ) -> CoherenceMetrics:
        """Compute all coherence metrics for the network."""
        metrics = CoherenceMetrics()

        if not nodes:
            return metrics

        # Local coherence: within each node
        local_scores = []
        for node in nodes.values():
            local_scores.append(node.representation.compute_internal_coherence())
        metrics.local_coherence = float(np.mean(local_scores)) if local_scores else 0.0

        # Pairwise coherence: between connected nodes
        pairwise_scores = []
        for node in nodes.values():
            for connected_id, weight in node.connections.items():
                if connected_id in nodes:
                    score = self._compute_pairwise_coherence(node, nodes[connected_id])
                    pairwise_scores.append(score * weight)
        metrics.pairwise_coherence = float(np.mean(pairwise_scores)) if pairwise_scores else 0.0

        # Constraint satisfaction
        constraint_scores = []
        for constraint in constraints:
            score = constraint.evaluate(nodes)
            constraint_scores.append(score * constraint.weight)
        metrics.constraint_satisfaction = float(np.mean(constraint_scores)) if constraint_scores else 1.0

        # Global coherence: overall network harmony
        metrics.global_coherence = self._compute_global_coherence(nodes)

        # Temporal coherence: compare to history
        if self.metrics_history:
            prev = self.metrics_history[-1]
            # Stability = similarity to previous state
            diff = abs(metrics.overall() - prev.overall())
            metrics.temporal_coherence = 1.0 - min(diff, 1.0)
        else:
            metrics.temporal_coherence = 0.5

        # Count conflicts
        metrics.conflict_count = self._count_conflicts(nodes, constraints)

        # Record history
        self.metrics_history.append(metrics)
        if len(self.metrics_history) > 100:
            self.metrics_history.pop(0)

        return metrics

    def _compute_pairwise_coherence(self, node_a: Node, node_b: Node) -> float:
        """Compute coherence between two nodes."""
        vec_a = node_a.representation.to_vector()
        vec_b = node_b.representation.to_vector()

        # Pad to same length
        max_len = max(len(vec_a), len(vec_b))
        vec_a = np.pad(vec_a, (0, max_len - len(vec_a)))
        vec_b = np.pad(vec_b, (0, max_len - len(vec_b)))

        # Cosine similarity
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        if norm_a == 0 or norm_b == 0:
            return 0.5  # Neutral if either is empty

        similarity = np.dot(vec_a, vec_b) / (norm_a * norm_b)
        return (similarity + 1) / 2  # Map to [0, 1]

    def _compute_global_coherence(self, nodes: Dict[str, Node]) -> float:
        """Compute global coherence across all nodes."""
        if len(nodes) < 2:
            return 1.0

        # Compute centroid of all representations
        vectors = []
        for node in nodes.values():
            vec = node.representation.to_vector()
            vectors.append(vec)

        # Pad all to same length
        max_len = max(len(v) for v in vectors)
        vectors = [np.pad(v, (0, max_len - len(v))) for v in vectors]

        # Compute variance from centroid
        centroid = np.mean(vectors, axis=0)
        distances = [np.linalg.norm(v - centroid) for v in vectors]
        avg_distance = np.mean(distances)

        # Convert to coherence (lower distance = higher coherence)
        # Normalize by expected max distance
        max_distance = np.sqrt(max_len)  # Theoretical max for unit vectors
        coherence = 1 - min(avg_distance / (max_distance + 1e-6), 1)

        return float(coherence)

    def _count_conflicts(
        self,
        nodes: Dict[str, Node],
        constraints: List[Constraint]
    ) -> int:
        """Count number of constraint violations (conflicts)."""
        count = 0
        for constraint in constraints:
            if constraint.evaluate(nodes) < self.conflict_threshold:
                count += 1
        return count

    def maximize_coherence(
        self,
        nodes: Dict[str, Node],
        constraints: List[Constraint],
        iterations: int = 10
    ) -> Tuple[CoherenceMetrics, List[str]]:
        """
        Run coherence maximization algorithm.

        This is the core process - iteratively adjusting beliefs
        to reduce conflicts and increase global coherence.

        Returns final metrics and list of actions taken.
        """
        actions = []

        for i in range(iterations):
            metrics = self.compute_metrics(nodes, constraints)

            if metrics.conflict_count == 0 and metrics.overall() > 0.9:
                actions.append(f"Iteration {i}: Coherence achieved ({metrics.overall():.3f})")
                break

            # Find worst constraint violations
            violations = self._find_violations(nodes, constraints)

            for constraint, score in violations[:3]:  # Focus on top 3 violations
                # Adjust beliefs to satisfy constraint
                adjustment = self._compute_adjustment(nodes, constraint, score)
                if adjustment:
                    self._apply_adjustment(nodes, adjustment)
                    actions.append(
                        f"Iteration {i}: Adjusted {adjustment['node']} "
                        f"(constraint: {constraint.constraint_type}, score: {score:.3f})"
                    )

            # Also do gradient-based global optimization
            self._gradient_step(nodes, constraints)

        return self.compute_metrics(nodes, constraints), actions

    def _find_violations(
        self,
        nodes: Dict[str, Node],
        constraints: List[Constraint]
    ) -> List[Tuple[Constraint, float]]:
        """Find constraints that are violated, sorted by severity."""
        violations = []
        for constraint in constraints:
            score = constraint.evaluate(nodes)
            if score < 0.8:  # Threshold for "good enough"
                violations.append((constraint, score))
        return sorted(violations, key=lambda x: x[1])

    def _compute_adjustment(
        self,
        nodes: Dict[str, Node],
        constraint: Constraint,
        current_score: float
    ) -> Optional[Dict]:
        """Compute how to adjust beliefs to satisfy a constraint."""
        relevant_nodes = [nodes[nid] for nid in constraint.node_ids if nid in nodes]
        if len(relevant_nodes) < 2:
            return None

        # For compatibility constraints: move beliefs toward average
        if constraint.constraint_type == "compatibility":
            # Find the node with lowest confidence (easiest to change)
            min_conf_node = min(
                relevant_nodes,
                key=lambda n: np.mean([b.confidence for b in n.representation.beliefs.values()]) if n.representation.beliefs else 1
            )

            # Compute target: weighted average of other nodes' beliefs
            other_nodes = [n for n in relevant_nodes if n.id != min_conf_node.id]

            return {
                'node': min_conf_node.id,
                'type': 'blend_toward_others',
                'others': [n.id for n in other_nodes],
                'strength': self.learning_rate * (1 - current_score)
            }

        return None

    def _apply_adjustment(self, nodes: Dict[str, Node], adjustment: Dict):
        """Apply a computed adjustment to the network."""
        if adjustment['type'] == 'blend_toward_others':
            target_node = nodes[adjustment['node']]
            other_nodes = [nodes[nid] for nid in adjustment['others'] if nid in nodes]
            strength = adjustment['strength']

            if not other_nodes:
                return

            # Compute average beliefs from others
            for belief_key, belief in target_node.representation.beliefs.items():
                other_values = []
                for other in other_nodes:
                    if belief_key in other.representation.beliefs:
                        other_belief = other.representation.beliefs[belief_key]
                        if isinstance(other_belief.content, (int, float)):
                            other_values.append(other_belief.content)

                if other_values and isinstance(belief.content, (int, float)):
                    target_value = np.mean(other_values)
                    belief.content = (1 - strength) * belief.content + strength * target_value
                    belief.coherence_score = min(1.0, belief.coherence_score + 0.1)

    def _gradient_step(self, nodes: Dict[str, Node], constraints: List[Constraint]):
        """Take a gradient step to improve overall coherence."""
        # Simple gradient approximation via finite differences
        epsilon = 0.01

        for node in nodes.values():
            for belief_key, belief in node.representation.beliefs.items():
                if not isinstance(belief.content, (int, float)):
                    continue

                # Compute gradient numerically
                original = belief.content

                # Forward step
                belief.content = original + epsilon
                forward_coherence = self._quick_coherence(nodes, constraints)

                # Backward step
                belief.content = original - epsilon
                backward_coherence = self._quick_coherence(nodes, constraints)

                # Restore and compute gradient
                belief.content = original
                gradient = (forward_coherence - backward_coherence) / (2 * epsilon)

                # Apply with momentum
                key = f"{node.id}_{belief_key}"
                if key in self.previous_gradients:
                    gradient = self.momentum * self.previous_gradients[key] + (1 - self.momentum) * gradient
                self.previous_gradients[key] = gradient

                # Update belief
                belief.content += self.learning_rate * gradient

    def _quick_coherence(self, nodes: Dict[str, Node], constraints: List[Constraint]) -> float:
        """Quick coherence estimate for gradient computation."""
        scores = [c.evaluate(nodes) for c in constraints]
        return float(np.mean(scores)) if scores else 0.5


class CoherenceOptimizer:
    """
    Advanced coherence optimization strategies.

    Implements various algorithms for finding coherent states:
    - Simulated annealing for escaping local minima
    - Belief propagation for distributed inference
    - Constraint propagation for hard constraints
    """

    def __init__(self, engine: CoherenceEngine):
        self.engine = engine

    def simulated_annealing(
        self,
        nodes: Dict[str, Node],
        constraints: List[Constraint],
        initial_temp: float = 1.0,
        cooling_rate: float = 0.95,
        iterations: int = 100
    ) -> Tuple[CoherenceMetrics, float]:
        """
        Simulated annealing for coherence optimization.

        Allows temporary decreases in coherence to escape local minima.
        """
        temperature = initial_temp
        current_metrics = self.engine.compute_metrics(nodes, constraints)
        best_score = current_metrics.overall()

        for i in range(iterations):
            # Save current state
            saved_beliefs = self._save_beliefs(nodes)

            # Make random perturbation
            self._perturb(nodes)

            # Evaluate
            new_metrics = self.engine.compute_metrics(nodes, constraints)
            new_score = new_metrics.overall()

            # Accept or reject
            delta = new_score - current_metrics.overall()
            if delta > 0 or np.random.random() < np.exp(delta / temperature):
                # Accept
                current_metrics = new_metrics
                if new_score > best_score:
                    best_score = new_score
            else:
                # Reject - restore
                self._restore_beliefs(nodes, saved_beliefs)

            # Cool down
            temperature *= cooling_rate

        return current_metrics, best_score

    def _save_beliefs(self, nodes: Dict[str, Node]) -> Dict:
        """Save current belief state."""
        state = {}
        for nid, node in nodes.items():
            state[nid] = {}
            for bkey, belief in node.representation.beliefs.items():
                state[nid][bkey] = (belief.content, belief.confidence)
        return state

    def _restore_beliefs(self, nodes: Dict[str, Node], state: Dict):
        """Restore belief state."""
        for nid, beliefs in state.items():
            if nid in nodes:
                for bkey, (content, conf) in beliefs.items():
                    if bkey in nodes[nid].representation.beliefs:
                        nodes[nid].representation.beliefs[bkey].content = content
                        nodes[nid].representation.beliefs[bkey].confidence = conf

    def _perturb(self, nodes: Dict[str, Node], magnitude: float = 0.1):
        """Apply random perturbation to beliefs."""
        for node in nodes.values():
            for belief in node.representation.beliefs.values():
                if isinstance(belief.content, (int, float)):
                    belief.content += np.random.randn() * magnitude
