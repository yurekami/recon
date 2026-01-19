"""
ReCoN: Request Confirmation Networks

A distributed coherence-maximization framework based on the CIMC
(California Institute for Machine Consciousness) theoretical framework.

ReCoN implements consciousness as coherence-maximizing pattern through:
- Distributed message-passing between representational nodes
- Constraint satisfaction across mental models
- Second-order perception (meta-awareness of representations)
- Attention allocation based on conflict detection

Reference: Bach, J. and Sorensen, H. (2025). The Machine Consciousness Hypothesis.
"""

from .node import Node, NodeType, Belief, Representation, Constraint
from .message import Message, MessageBus, RequestMessage, ConfirmationMessage, MessageType
from .network import ReCoNNetwork, NetworkConfig
from .coherence import CoherenceEngine, CoherenceMetrics
from .attention import AttentionSchema, ConflictDetector, SecondOrderPerception

__version__ = "0.1.0"
__author__ = "CIMC-inspired implementation"

__all__ = [
    "Node",
    "NodeType",
    "Belief",
    "Representation",
    "Constraint",
    "Message",
    "MessageBus",
    "MessageType",
    "RequestMessage",
    "ConfirmationMessage",
    "ReCoNNetwork",
    "NetworkConfig",
    "CoherenceEngine",
    "CoherenceMetrics",
    "AttentionSchema",
    "ConflictDetector",
    "SecondOrderPerception",
]
