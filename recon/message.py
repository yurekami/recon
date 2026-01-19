"""
Message: Communication primitives for the ReCoN network.

The core of ReCoN is message passing:
- RequestMessages: "Does this belief make sense to you?"
- ConfirmationMessages: "Yes/No, here's my perspective"

This implements the distributed coherence mechanism where
nodes negotiate shared understanding through communication.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any, List
from enum import Enum
from uuid import uuid4


class MessageType(Enum):
    """Types of messages in the ReCoN protocol."""
    REQUEST = "request"           # Request for confirmation
    CONFIRMATION = "confirmation"  # Response to request
    BROADCAST = "broadcast"        # Announce to all connected
    ATTENTION = "attention"        # Priority signal
    CONFLICT = "conflict"          # Explicit conflict notification
    SYNC = "sync"                  # Synchronization message


@dataclass
class Message:
    """Base message class for ReCoN communication."""
    id: str = field(default_factory=lambda: str(uuid4())[:8])
    source_id: str = ""
    target_id: str = ""  # Empty for broadcast
    message_type: MessageType = MessageType.REQUEST
    timestamp: float = 0.0
    priority: float = 0.5  # Higher = more urgent
    ttl: int = 3  # Time to live (hops)

    def decay(self) -> bool:
        """Decrease TTL, return True if message should die."""
        self.ttl -= 1
        return self.ttl <= 0


@dataclass
class RequestMessage(Message):
    """
    A request for confirmation of a belief.

    Nodes send these to connected nodes asking:
    "Is my belief X compatible with your understanding?"
    """
    message_type: MessageType = field(default=MessageType.REQUEST)
    belief: Any = None  # The belief seeking confirmation
    context: dict = field(default_factory=dict)  # Additional context
    required_response: bool = True

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid4())[:8]


@dataclass
class ConfirmationMessage(Message):
    """
    A response to a request message.

    Contains:
    - How compatible the belief is with this node's understanding
    - Optionally, a counter-belief if there's disagreement
    """
    message_type: MessageType = field(default=MessageType.CONFIRMATION)
    original_request_id: str = ""
    compatibility_score: float = 0.5  # [0, 1] how much we agree
    counter_belief: Any = None  # Our alternative view if disagreeing
    confidence: float = 0.5  # How confident we are in our response
    explanation: str = ""  # Optional explanation

    def is_confirming(self, threshold: float = 0.5) -> bool:
        """Check if this is a positive confirmation."""
        return self.compatibility_score >= threshold

    def is_conflicting(self, threshold: float = 0.3) -> bool:
        """Check if this indicates a conflict."""
        return self.compatibility_score < threshold


@dataclass
class BroadcastMessage(Message):
    """
    A message sent to all connected nodes.

    Used for announcing significant state changes or
    requesting global attention.
    """
    message_type: MessageType = field(default=MessageType.BROADCAST)
    content: Any = None
    scope: str = "local"  # local, global, or specific node types


@dataclass
class AttentionMessage(Message):
    """
    A high-priority signal requesting attention focus.

    This is how nodes signal conflicts or important updates
    that require immediate coherence resolution.
    """
    message_type: MessageType = field(default=MessageType.ATTENTION)
    priority: float = 0.9  # High by default
    attention_target: str = ""  # What to attend to
    urgency: float = 0.5
    conflict_level: float = 0.0  # 0 = no conflict, 1 = severe conflict

    def __post_init__(self):
        # Priority scales with conflict level
        self.priority = max(self.priority, 0.5 + 0.5 * self.conflict_level)


@dataclass
class ConflictMessage(Message):
    """
    Explicit notification of a detected conflict.

    Sent when beliefs are incompatible and require resolution.
    """
    message_type: MessageType = field(default=MessageType.CONFLICT)
    conflicting_beliefs: List[Any] = field(default_factory=list)
    conflict_type: str = "logical"  # logical, temporal, semantic
    severity: float = 0.5
    suggested_resolution: Optional[Any] = None


class MessageBus:
    """
    Central message routing for the ReCoN network.

    Handles:
    - Message queuing and delivery
    - Priority ordering
    - Broadcast distribution
    - Message history for debugging
    """

    def __init__(self, max_history: int = 1000):
        self.queues: dict[str, List[Message]] = {}  # node_id -> messages
        self.history: List[Message] = []
        self.max_history = max_history
        self.message_count = 0

    def register_node(self, node_id: str):
        """Register a node to receive messages."""
        if node_id not in self.queues:
            self.queues[node_id] = []

    def send(self, message: Message, connections: dict[str, float] = None):
        """Send a message to its target(s)."""
        self.message_count += 1
        self._record(message)

        if message.target_id:
            # Direct message
            if message.target_id in self.queues:
                self.queues[message.target_id].append(message)
        elif connections:
            # Broadcast to connections
            for node_id in connections:
                if node_id in self.queues and node_id != message.source_id:
                    self.queues[node_id].append(message)

    def receive(self, node_id: str) -> List[Message]:
        """Get all pending messages for a node."""
        if node_id not in self.queues:
            return []
        messages = sorted(self.queues[node_id], key=lambda m: -m.priority)
        self.queues[node_id] = []
        return messages

    def _record(self, message: Message):
        """Record message to history."""
        self.history.append(message)
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_stats(self) -> dict:
        """Get message bus statistics."""
        return {
            'total_messages': self.message_count,
            'pending_messages': sum(len(q) for q in self.queues.values()),
            'registered_nodes': len(self.queues),
            'history_size': len(self.history)
        }
