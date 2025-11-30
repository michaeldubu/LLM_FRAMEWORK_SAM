"""
Synergistic Autonomous Models (SAM) - Core Data Structures
Built by SAAAM LLC |Michael Wofford
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set, Tuple, Callable
from collections import defaultdict, deque
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class Event:
    type: str  # utterance, subject, action, object, etc.
    text: str
    id: str = ""  # Auto-generated in __post_init__ if not provided
    parent: Optional[str] = None
    confidence: float = 1.0
    trust: float = 1.0  # Anti-adversarial measure
    roles: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    children: List[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())

    def add_child(self, child_id: str):
        if child_id not in self.children:
            self.children.append(child_id)

    def get_hierarchy_depth(self) -> int:
        """Get depth in event hierarchy"""
        depth = 0
        current_parent = self.parent
        while current_parent:
            depth += 1
            current_parent = None  # Would need event store to traverse
        return depth


@dataclass
class Concept:
    id: str
    embedding: np.ndarray
    stats: Dict[str, Any] = field(
        default_factory=lambda: {
            "usage_count": 0,
            "last_seen": time.time(),
            "confidence": 0.5,
            "birth_time": time.time(),
            "contexts": set(),
            "activation_strength": 0.0,
        }
    )
    relations: Dict[str, List[str]] = field(default_factory=dict)
    code_hooks: Dict[str, List[Callable]] = field(default_factory=dict)
    text_representations: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())

    def activate(self, strength: float = 1.0):
        """Activate this concept with given strength"""
        self.stats["usage_count"] += 1
        self.stats["last_seen"] = time.time()
        self.stats["activation_strength"] = max(
            self.stats["activation_strength"], strength
        )

        # Execute code hooks on activation
        for hook_type, hooks in self.code_hooks.items():
            for hook in hooks:
                try:
                    hook(self, strength)
                except Exception as e:
                    logger.warning(f"Hook execution failed: {e}")

    def add_relation(self, relation_type: str, target_concept_id: str):
        """Add relation to another concept"""
        if relation_type not in self.relations:
            self.relations[relation_type] = []
        if target_concept_id not in self.relations[relation_type]:
            self.relations[relation_type].append(target_concept_id)

    def get_similarity(self, other: "Concept") -> float:
        """Compute cosine similarity with another concept"""
        if self.embedding is None or other.embedding is None:
            return 0.0

        norm_self = np.linalg.norm(self.embedding)
        norm_other = np.linalg.norm(other.embedding)

        if norm_self == 0 or norm_other == 0:
            return 0.0

        return np.dot(self.embedding, other.embedding) / (norm_self * norm_other)


@dataclass
class Edge:
    src: str
    dst: str
    type: str
    weight: float
    support_pos: int = 0
    support_neg: int = 0
    last_used: float = field(default_factory=time.time)
    created_time: float = field(default_factory=time.time)
    reliability: float = 0.5

    def update_support(self, positive: bool, learning_rate: float = 0.1):
        """Update edge support based on evidence"""
        if positive:
            self.support_pos += 1
        else:
            self.support_neg += 1

        self.last_used = time.time()

        # Update weight based on support ratio
        total_support = self.support_pos + self.support_neg
        if total_support > 0:
            support_ratio = self.support_pos / total_support
            self.weight = (
                1 - learning_rate
            ) * self.weight + learning_rate * support_ratio
            self.reliability = min(
                1.0, total_support / 10.0
            )  # More evidence = more reliable

    def is_stale(self, staleness_threshold: float = 3600.0) -> bool:
        """Check if edge is stale (unused for too long)"""
        return time.time() - self.last_used > staleness_threshold

    def get_strength(self) -> float:
        """Get effective strength considering weight and reliability"""
        return self.weight * self.reliability


@dataclass
class Workspace:
    """
    The cognitive focus - limited capacity short-term active state.
    This is where the magic happens!
    """

    active_events: List[Event] = field(default_factory=list)
    active_concepts: List[Concept] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    goals: List[str] = field(default_factory=list)
    max_events: int = 20
    max_concepts: int = 15
    max_hypotheses: int = 10
    max_goals: int = 5
    decay_rate: float = 0.95
    focus_strength: Dict[str, float] = field(default_factory=dict)

    def add_event(self, event: Event, strength: float = 1.0):
        """Add event to workspace with attention management"""
        if len(self.active_events) >= self.max_events:
            self._evict_weakest_event()

        self.active_events.append(event)
        self.focus_strength[f"event_{event.id}"] = strength
        logger.info(f"Added event to workspace: {event.type} - {event.text[:50]}")

    def add_concept(self, concept: Concept, strength: float = 1.0):
        """Add concept to workspace"""
        if len(self.active_concepts) >= self.max_concepts:
            self._evict_weakest_concept()

        self.active_concepts.append(concept)
        self.focus_strength[f"concept_{concept.id}"] = strength
        concept.activate(strength)
        logger.info(f"Activated concept in workspace: {concept.id}")

    def _evict_weakest_event(self):
        """Remove weakest event to make room"""
        if not self.active_events:
            return

        weakest_idx = 0
        weakest_strength = float("inf")

        for i, event in enumerate(self.active_events):
            strength = self.focus_strength.get(f"event_{event.id}", 0.0)
            if strength < weakest_strength:
                weakest_strength = strength
                weakest_idx = i

        removed_event = self.active_events.pop(weakest_idx)
        self.focus_strength.pop(f"event_{removed_event.id}", None)
        logger.debug(f"Evicted weak event: {removed_event.type}")

    def _evict_weakest_concept(self):
        """Remove weakest concept to make room"""
        if not self.active_concepts:
            return

        weakest_idx = 0
        weakest_strength = float("inf")

        for i, concept in enumerate(self.active_concepts):
            strength = self.focus_strength.get(f"concept_{concept.id}", 0.0)
            if strength < weakest_strength:
                weakest_strength = strength
                weakest_idx = i

        removed_concept = self.active_concepts.pop(weakest_idx)
        self.focus_strength.pop(f"concept_{removed_concept.id}", None)
        logger.debug(f"Evicted weak concept: {removed_concept.id}")

    def decay_attention(self):
        """Apply decay to all attention strengths"""
        for key in self.focus_strength:
            self.focus_strength[key] *= self.decay_rate

        # Remove very weak items
        to_remove = [k for k, v in self.focus_strength.items() if v < 0.01]
        for key in to_remove:
            if key.startswith("event_"):
                event_id = key.split("_")[1]
                self.active_events = [e for e in self.active_events if e.id != event_id]
            elif key.startswith("concept_"):
                concept_id = key.split("_")[1]
                self.active_concepts = [
                    c for c in self.active_concepts if c.id != concept_id
                ]
            del self.focus_strength[key]

    def get_context_vector(self) -> np.ndarray:
        """Generate context vector from active workspace"""
        vectors = []

        # Collect concept embeddings weighted by focus strength
        for concept in self.active_concepts:
            if concept.embedding is not None:
                strength = self.focus_strength.get(f"concept_{concept.id}", 0.1)
                vectors.append(concept.embedding * strength)

        # Collect event embeddings if available
        for event in self.active_events:
            if event.embedding is not None:
                strength = self.focus_strength.get(f"event_{event.id}", 0.1)
                vectors.append(event.embedding * strength)

        if not vectors:
            return np.zeros(512)  # Default embedding size

        # Return normalized weighted average
        context = np.mean(vectors, axis=0)
        norm = np.linalg.norm(context)
        return context / norm if norm > 0 else context


@dataclass
class Action:
    """
    Output action with confidence and intent tracking.
    """

    type: str
    content: Any
    intent: str
    confidence: float
    estimated_cost: float = 0.0
    execution_time: Optional[float] = None
    success: Optional[bool] = None

    def execute(self) -> bool:
        """Execute this action - override in subclasses"""
        start_time = time.time()
        try:
            # Base execution logic
            self.success = True
            return True
        except Exception as e:
            logger.error(f"Action execution failed: {e}")
            self.success = False
            return False
        finally:
            self.execution_time = time.time() - start_time


@dataclass
class Proposal:
    """
    Expert proposal for action with evidence and confidence.
    """

    expert_id: str
    action: Action
    confidence: float
    estimated_cost: float
    evidence: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    priority: float = 0.0

    def get_score(self, expert_reliability: float = 1.0) -> float:
        """Calculate proposal score considering expert reliability"""
        base_score = self.confidence * expert_reliability
        cost_penalty = min(
            0.5, self.estimated_cost / 10.0
        )  # Penalize expensive actions
        priority_boost = min(0.3, self.priority / 5.0)  # Boost high priority

        return base_score - cost_penalty + priority_boost


# Performance monitoring
@dataclass
class PerformanceMetrics:
    """Track system performance and statistics"""

    events_processed: int = 0
    concepts_created: int = 0
    concepts_merged: int = 0
    edges_created: int = 0
    edges_pruned: int = 0
    actions_executed: int = 0
    average_response_time: float = 0.0
    memory_usage: float = 0.0
    start_time: float = field(default_factory=time.time)

    def update_response_time(self, response_time: float):
        """Update average response time with exponential moving average"""
        alpha = 0.1  # Smoothing factor
        if self.average_response_time == 0:
            self.average_response_time = response_time
        else:
            self.average_response_time = (
                alpha * response_time + (1 - alpha) * self.average_response_time
            )

    def get_uptime(self) -> float:
        """Get system uptime in seconds"""
        return time.time() - self.start_time

    def print_stats(self):
        """Print performance statistics"""
        uptime = self.get_uptime()
        print(f"\nSAM PERFORMANCE STATS")
        print(f"Uptime: {uptime:.2f}s")
        print(f"Events Processed: {self.events_processed}")
        print(f"Concepts Created: {self.concepts_created}")
        print(f"Concepts Merged: {self.concepts_merged}")
        print(f"Edges Created: {self.edges_created}")
        print(f"Actions Executed: {self.actions_executed}")
        print(f"Avg Response Time: {self.average_response_time:.4f}s")
        print(f"Events/sec: {self.events_processed / uptime:.2f}")


if __name__ == "__main__":
    # Quick test of core structures
    print("SAM CORE STRUCTURES INITIALIZED!")

    # Create test event
    event = Event(id="test_1", type="utterance", text="Hello SAM!", confidence=0.95)

    # Create test concept
    concept = Concept(
        id="greeting_concept",
        embedding=np.random.rand(512),
    )

    # Create workspace and add items
    workspace = Workspace()
    workspace.add_event(event, strength=0.9)
    workspace.add_concept(concept, strength=0.8)

    print(f"Event created: {event.type} - {event.text}")
    print(f"Concept activated: {concept.id}")
    print(
        f"Workspace has {len(workspace.active_events)} events, {len(workspace.active_concepts)} concepts"
    )
    print("Core structures ready for cognitive revolution!")
