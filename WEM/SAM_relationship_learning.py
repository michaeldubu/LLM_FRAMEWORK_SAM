"""
SAM Relationship Learning - Concept Graph Evolution
Real cognitive graph learning through co-activation patterns.

Implements:
- Hebbian learning ("fire together, wire together")
- Multi-type relationship discovery
- Temporal co-occurrence analysis
- Evidence-based relationship strengthening
- Dynamic graph evolution

Concepts learn semantic relationships through actual cognitive patterns.
Built by SAAAM LLC - Michael Wofford
"""

import numpy as np
import time
import threading
from typing import Dict, List, Tuple, Set, Optional, Any
from collections import defaultdict, deque
from dataclasses import dataclass, field
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class RelationType(Enum):
    """Types of relationships between concepts"""

    SEMANTIC = "semantic"  # General semantic similarity
    TEMPORAL = "temporal"  # Sequential/temporal relationship
    CAUSAL = "causal"  # Cause-effect relationship
    HIERARCHICAL = "hierarchical"  # Part-of, is-a relationships
    CONTRADICTORY = "contradictory"  # Opposing concepts
    ANALOGOUS = "analogous"  # Similar structure/pattern
    CO_OCCURRENCE = "co_occurrence"  # Simply co-occur frequently


@dataclass
class RelationshipEvidence:
    """Evidence for a relationship between two concepts"""

    relation_type: RelationType
    strength: float  # 0.0 to 1.0
    confidence: float  # How certain we are about this relationship
    co_activation_count: int = 0
    last_activation: float = field(default_factory=time.time)
    temporal_proximity: float = 1.0  # How close in time they activate
    embedding_similarity: float = 0.0  # Cosine similarity of embeddings
    activation_correlation: float = 0.0  # Correlation of activation patterns
    evidence_history: List[float] = field(
        default_factory=list
    )  # Track evidence over time

    def update_evidence(self, new_evidence: float, learning_rate: float = 0.1):
        """Update relationship strength with new evidence"""
        # Exponential moving average
        self.strength = (
            1 - learning_rate
        ) * self.strength + learning_rate * new_evidence

        # Track evidence history for confidence estimation
        self.evidence_history.append(new_evidence)
        if len(self.evidence_history) > 100:
            self.evidence_history.pop(0)

        # Confidence increases with consistent evidence
        if len(self.evidence_history) >= 5:
            evidence_variance = np.var(self.evidence_history[-10:])
            # Low variance = high confidence
            self.confidence = min(
                1.0, self.confidence + 0.05 * (1.0 - evidence_variance)
            )

        self.last_activation = time.time()
        self.co_activation_count += 1

    def decay(self, decay_rate: float = 0.95):
        """Decay relationship strength over time"""
        time_since_activation = time.time() - self.last_activation

        # More aggressive decay if not recently activated
        if time_since_activation > 3600:  # 1 hour
            decay_factor = decay_rate ** (time_since_activation / 3600)
            self.strength *= decay_factor
            self.confidence *= 0.99  # Slowly lose confidence too


class CoActivationTracker:
    """
    Tracks which concepts activate together in workspace.
    Uses sliding window to maintain temporal context.
    """

    def __init__(self, window_size: int = 100, temporal_window: float = 60.0):
        self.window_size = window_size
        self.temporal_window = temporal_window  # seconds

        # Sliding window of recent activations
        self.activation_history: deque = deque(maxlen=window_size)

        # Co-activation matrix: {(concept1_id, concept2_id): count}
        self.coactivation_matrix: Dict[Tuple[str, str], float] = defaultdict(float)

        # Track activation strengths for correlation
        self.activation_strengths: Dict[str, List[float]] = defaultdict(list)

        # Track temporal proximity
        self.last_activation_time: Dict[str, float] = {}

        self.lock = threading.Lock()

    def record_activation(
        self, concept_ids: List[str], activation_strengths: Dict[str, float]
    ):
        """Record a set of concepts activating together"""
        with self.lock:
            timestamp = time.time()

            # Add to activation history
            self.activation_history.append(
                {
                    "concepts": set(concept_ids),
                    "strengths": activation_strengths.copy(),
                    "timestamp": timestamp,
                }
            )

            # Update activation strengths for correlation analysis
            for concept_id in concept_ids:
                strength = activation_strengths.get(concept_id, 0.0)
                self.activation_strengths[concept_id].append(strength)

                # Keep only recent history
                if len(self.activation_strengths[concept_id]) > 1000:
                    self.activation_strengths[concept_id] = self.activation_strengths[
                        concept_id
                    ][-1000:]

                self.last_activation_time[concept_id] = timestamp

            # Update co-activation matrix for all pairs
            for i, concept1 in enumerate(concept_ids):
                for concept2 in concept_ids[i + 1 :]:
                    # Order pairs consistently
                    pair = tuple(sorted([concept1, concept2]))

                    # Weight by combined activation strength
                    strength1 = activation_strengths.get(concept1, 0.0)
                    strength2 = activation_strengths.get(concept2, 0.0)
                    weight = (strength1 + strength2) / 2.0

                    self.coactivation_matrix[pair] += weight

            # Clean old activations outside temporal window
            self._cleanup_old_activations(timestamp)

    def _cleanup_old_activations(self, current_time: float):
        """Remove activations outside temporal window"""
        cutoff_time = current_time - self.temporal_window

        # Remove from history
        while (
            self.activation_history
            and self.activation_history[0]["timestamp"] < cutoff_time
        ):
            old_activation = self.activation_history.popleft()

            # Decrease co-activation counts
            concepts = list(old_activation["concepts"])
            for i, c1 in enumerate(concepts):
                for c2 in concepts[i + 1 :]:
                    pair = tuple(sorted([c1, c2]))
                    if pair in self.coactivation_matrix:
                        weight = (
                            old_activation["strengths"].get(c1, 0.0)
                            + old_activation["strengths"].get(c2, 0.0)
                        ) / 2.0
                        self.coactivation_matrix[pair] -= weight

                        # Remove if count becomes negligible
                        if self.coactivation_matrix[pair] < 0.01:
                            del self.coactivation_matrix[pair]

    def get_coactivation_strength(self, concept1_id: str, concept2_id: str) -> float:
        """Get co-activation strength between two concepts"""
        pair = tuple(sorted([concept1_id, concept2_id]))
        return self.coactivation_matrix.get(pair, 0.0)

    def get_temporal_proximity(self, concept1_id: str, concept2_id: str) -> float:
        """Calculate how close in time two concepts typically activate"""
        with self.lock:
            time1 = self.last_activation_time.get(concept1_id)
            time2 = self.last_activation_time.get(concept2_id)

            if time1 is None or time2 is None:
                return 0.0

            time_diff = abs(time1 - time2)

            # Convert to proximity score (closer in time = higher score)
            # Use exponential decay: e^(-time_diff/scale)
            proximity = np.exp(-time_diff / 10.0)  # 10 second scale

            return proximity

    def get_activation_correlation(self, concept1_id: str, concept2_id: str) -> float:
        """Calculate correlation between activation patterns"""
        with self.lock:
            strengths1 = self.activation_strengths.get(concept1_id, [])
            strengths2 = self.activation_strengths.get(concept2_id, [])

            if len(strengths1) < 5 or len(strengths2) < 5:
                return 0.0

            # Align to SAMe length (use recent history)
            min_len = min(len(strengths1), len(strengths2), 100)
            s1 = np.array(strengths1[-min_len:])
            s2 = np.array(strengths2[-min_len:])

            # Calculate Pearson correlation
            if np.std(s1) == 0 or np.std(s2) == 0:
                return 0.0

            correlation = np.corrcoef(s1, s2)[0, 1]

            # Handle NaN
            if np.isnan(correlation):
                return 0.0

            return float(correlation)

    def get_top_coactivations(self, k: int = 50) -> List[Tuple[Tuple[str, str], float]]:
        """Get top-k most co-activated concept pairs"""
        with self.lock:
            sorted_pairs = sorted(
                self.coactivation_matrix.items(), key=lambda x: x[1], reverse=True
            )
            return sorted_pairs[:k]


class RelationshipLearner:
    """
    Main relationship learning system.
    Discovers and strengthens relationships through Hebbian learning.
    """

    def __init__(self, concept_graph, learning_rate: float = 0.15):
        self.concept_graph = concept_graph
        self.learning_rate = learning_rate

        # Co-activation tracking
        self.coactivation_tracker = CoActivationTracker(
            window_size=200,
            temporal_window=120.0,  # 2 minutes
        )

        # Relationship evidence storage
        # {(concept1_id, concept2_id, relation_type): RelationshipEvidence}
        self.relationship_evidence: Dict[
            Tuple[str, str, RelationType], RelationshipEvidence
        ] = {}

        # Relationship type classifiers
        self.type_thresholds = {
            RelationType.SEMANTIC: 0.6,  # High embedding similarity
            RelationType.TEMPORAL: 0.7,  # High temporal proximity
            RelationType.CAUSAL: 0.5,  # Moderate correlation + temporal order
            RelationType.CO_OCCURRENCE: 0.3,  # Just need to co-occur
        }

        # Learning statistics
        self.stats = {
            "relationships_discovered": 0,
            "relationships_strengthened": 0,
            "relationships_pruned": 0,
            "learning_cycles": 0,
        }

        self.lock = threading.Lock()

        logger.info("RelationshipLearner initialized - ready for Hebbian learning! 🔥")

    def record_workspace_activation(self, workspace):
        """Record current workspace state for relationship learning"""
        # Get active concepts
        active_concept_ids = [c.id for c in workspace.active_concepts]

        if len(active_concept_ids) < 2:
            return  # Need at least 2 concepts to form relationships

        # Get activation strengths
        activation_strengths = {}
        for concept in workspace.active_concepts:
            strength = workspace.focus_strength.get(f"concept_{concept.id}", 0.0)
            activation_strengths[concept.id] = strength

        # Record in co-activation tracker
        self.coactivation_tracker.record_activation(
            active_concept_ids, activation_strengths
        )

    def learn_relationships(self):
        """
        Main learning cycle - discover and strengthen relationships.
        This is where Hebbian learning happens!
        """
        with self.lock:
            self.stats["learning_cycles"] += 1

            # Get top co-activated pairs
            top_pairs = self.coactivation_tracker.get_top_coactivations(k=100)

            if not top_pairs:
                return

            logger.debug(f"Learning from {len(top_pairs)} co-activated concept pairs")

            for (concept1_id, concept2_id), coactivation_strength in top_pairs:
                # Skip if concepts don't exist
                if concept1_id not in self.concept_graph.concepts:
                    continue
                if concept2_id not in self.concept_graph.concepts:
                    continue

                concept1 = self.concept_graph.concepts[concept1_id]
                concept2 = self.concept_graph.concepts[concept2_id]

                # Gather evidence for relationship
                evidence = self._gather_relationship_evidence(
                    concept1, concept2, coactivation_strength
                )

                # Determine relationship type(s)
                relationship_types = self._classify_relationship_types(evidence)

                # Update or create relationships
                for rel_type in relationship_types:
                    self._update_or_create_relationship(
                        concept1_id, concept2_id, rel_type, evidence
                    )

            # Decay old relationships
            self._decay_relationships()

            # Prune very weak relationships
            self._prune_weak_relationships(threshold=0.05)

    def _gather_relationship_evidence(
        self, concept1, concept2, coactivation_strength: float
    ) -> Dict[str, float]:
        """Gather all evidence for a potential relationship"""

        evidence = {
            "coactivation_strength": coactivation_strength,
        }

        # Embedding similarity
        if concept1.embedding is not None and concept2.embedding is not None:
            similarity = np.dot(concept1.embedding, concept2.embedding) / (
                np.linalg.norm(concept1.embedding) * np.linalg.norm(concept2.embedding)
                + 1e-10
            )
            evidence["embedding_similarity"] = float(similarity)
        else:
            evidence["embedding_similarity"] = 0.0

        # Temporal proximity
        temporal_proximity = self.coactivation_tracker.get_temporal_proximity(
            concept1.id, concept2.id
        )
        evidence["temporal_proximity"] = temporal_proximity

        # Activation correlation
        correlation = self.coactivation_tracker.get_activation_correlation(
            concept1.id, concept2.id
        )
        evidence["activation_correlation"] = correlation

        # Usage pattern similarity
        usage1 = concept1.stats["usage_count"]
        usage2 = concept2.stats["usage_count"]
        max_usage = max(usage1, usage2, 1)
        usage_similarity = 1.0 - abs(usage1 - usage2) / max_usage
        evidence["usage_similarity"] = usage_similarity

        # Context overlap
        contexts1 = concept1.stats.get("contexts", set())
        contexts2 = concept2.stats.get("contexts", set())
        if contexts1 and contexts2:
            overlap = len(contexts1 & contexts2) / len(contexts1 | contexts2)
            evidence["context_overlap"] = overlap
        else:
            evidence["context_overlap"] = 0.0

        return evidence

    def _classify_relationship_types(
        self, evidence: Dict[str, float]
    ) -> List[RelationType]:
        """Classify what type(s) of relationship exist based on evidence"""

        relationship_types = []

        # Semantic relationship: high embedding similarity
        if (
            evidence["embedding_similarity"]
            >= self.type_thresholds[RelationType.SEMANTIC]
        ):
            relationship_types.append(RelationType.SEMANTIC)

        # Temporal relationship: high temporal proximity
        if (
            evidence["temporal_proximity"]
            >= self.type_thresholds[RelationType.TEMPORAL]
        ):
            relationship_types.append(RelationType.TEMPORAL)

        # Causal relationship: moderate correlation + temporal order
        if (
            evidence["activation_correlation"]
            >= self.type_thresholds[RelationType.CAUSAL]
            and evidence["temporal_proximity"] > 0.5
        ):
            relationship_types.append(RelationType.CAUSAL)

        # Co-occurrence: just need to co-activate
        if (
            evidence["coactivation_strength"]
            >= self.type_thresholds[RelationType.CO_OCCURRENCE]
        ):
            relationship_types.append(RelationType.CO_OCCURRENCE)

        # Analogous: high correlation but low similarity (similar pattern, different content)
        if (
            evidence["activation_correlation"] > 0.7
            and evidence["embedding_similarity"] < 0.3
        ):
            relationship_types.append(RelationType.ANALOGOUS)

        # If no specific type identified but strong co-activation, default to co-occurrence
        if not relationship_types and evidence["coactivation_strength"] > 0.5:
            relationship_types.append(RelationType.CO_OCCURRENCE)

        return relationship_types

    def _update_or_create_relationship(
        self,
        concept1_id: str,
        concept2_id: str,
        rel_type: RelationType,
        evidence: Dict[str, float],
    ):
        """Update existing relationship or create new one"""

        # Create consistent key (ordered)
        key = (min(concept1_id, concept2_id), max(concept1_id, concept2_id), rel_type)

        # Calculate relationship strength from evidence
        # Weighted combination of evidence factors
        weights = {
            "coactivation_strength": 0.4,
            "embedding_similarity": 0.2,
            "temporal_proximity": 0.15,
            "activation_correlation": 0.15,
            "context_overlap": 0.1,
        }

        relationship_strength = sum(
            evidence.get(factor, 0.0) * weight for factor, weight in weights.items()
        )

        # Clip to valid range
        relationship_strength = np.clip(relationship_strength, 0.0, 1.0)

        # Update or create
        if key in self.relationship_evidence:
            # Update existing
            rel_evidence = self.relationship_evidence[key]
            rel_evidence.update_evidence(relationship_strength, self.learning_rate)
            rel_evidence.temporal_proximity = evidence["temporal_proximity"]
            rel_evidence.embedding_similarity = evidence["embedding_similarity"]
            rel_evidence.activation_correlation = evidence["activation_correlation"]

            self.stats["relationships_strengthened"] += 1

        else:
            # Create new
            rel_evidence = RelationshipEvidence(
                relation_type=rel_type,
                strength=relationship_strength,
                confidence=0.4,  # Start with moderate confidence (will build with evidence)
                temporal_proximity=evidence["temporal_proximity"],
                embedding_similarity=evidence["embedding_similarity"],
                activation_correlation=evidence["activation_correlation"],
            )
            self.relationship_evidence[key] = rel_evidence

            self.stats["relationships_discovered"] += 1

            logger.debug(
                f"Discovered {rel_type.value} relationship: "
                f"{concept1_id[:20]} <-> {concept2_id[:20]} (strength: {relationship_strength:.3f})"
            )

        # Also add to concept graph edges if strong enough
        # Lower confidence threshold for faster relationship formation
        if rel_evidence.strength > 0.3 and rel_evidence.confidence > 0.35:
            self.concept_graph.add_relationship(
                concept1_id, concept2_id, rel_type.value, rel_evidence.strength
            )

    def _decay_relationships(self):
        """Apply decay to all relationships"""
        for rel_evidence in self.relationship_evidence.values():
            rel_evidence.decay(decay_rate=0.98)

    def _prune_weak_relationships(self, threshold: float = 0.05):
        """Remove relationships that have decayed below threshold"""
        to_remove = []

        for key, rel_evidence in self.relationship_evidence.items():
            if rel_evidence.strength < threshold:
                to_remove.append(key)

        for key in to_remove:
            del self.relationship_evidence[key]
            self.stats["relationships_pruned"] += 1

        if to_remove:
            logger.debug(f"Pruned {len(to_remove)} weak relationships")

    def get_statistics(self) -> Dict[str, Any]:
        """Get learning statistics"""
        with self.lock:
            return {
                **self.stats,
                "active_relationships": len(self.relationship_evidence),
                "coactivation_pairs": len(
                    self.coactivation_tracker.coactivation_matrix
                ),
                "relationship_types_breakdown": self._get_type_breakdown(),
            }

    def _get_type_breakdown(self) -> Dict[str, int]:
        """Get count of each relationship type"""
        breakdown = defaultdict(int)
        for (_, _, rel_type), _ in self.relationship_evidence.items():
            breakdown[rel_type.value] += 1
        return dict(breakdown)

    def get_strongest_relationships(self, k: int = 20) -> List[Dict[str, Any]]:
        """Get top-k strongest relationships"""
        with self.lock:
            sorted_rels = sorted(
                self.relationship_evidence.items(),
                key=lambda x: x[1].strength * x[1].confidence,
                reverse=True,
            )

            results = []
            for (c1_id, c2_id, rel_type), evidence in sorted_rels[:k]:
                results.append(
                    {
                        "concept1": c1_id,
                        "concept2": c2_id,
                        "type": rel_type.value,
                        "strength": evidence.strength,
                        "confidence": evidence.confidence,
                        "co_activations": evidence.co_activation_count,
                    }
                )

            return results


# Background learning process
class RelationshipLearningDaemon:
    """
    Background daemon that continuously learns relationships.
    Runs in separate thread and periodically updates relationships.
    """

    def __init__(
        self, relationship_learner: RelationshipLearner, learning_interval: float = 10.0
    ):
        self.learner = relationship_learner
        self.learning_interval = learning_interval
        self.running = False
        self.thread = None

    def start(self):
        """Start background learning"""
        if self.running:
            return

        self.running = True
        self.thread = threading.Thread(target=self._learning_loop, daemon=True)
        self.thread.start()
        logger.info("Relationship learning daemon started")

    def stop(self):
        """Stop background learning"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5.0)
        logger.info("Relationship learning daemon stopped")

    def _learning_loop(self):
        """Main learning loop"""
        while self.running:
            try:
                # Learn relationships
                self.learner.learn_relationships()

                # Log stats periodically
                if self.learner.stats["learning_cycles"] % 10 == 0:
                    stats = self.learner.get_statistics()
                    logger.info(
                        f"Relationship learning stats: "
                        f"{stats['active_relationships']} active, "
                        f"{stats['relationships_discovered']} discovered, "
                        f"{stats['relationships_strengthened']} strengthened"
                    )

                time.sleep(self.learning_interval)

            except Exception as e:
                logger.error(f"Error in relationship learning loop: {e}")
                time.sleep(30.0)  # Back off on error


# Integration helper
def integrate_relationship_learning(SAM_system):
    """
    Integrate relationship learning into existing SAM system.
    Call this to add relationship learning to your SAM instance.
    """

    # Create relationship learner
    learner = RelationshipLearner(
        concept_graph=SAM_system.concept_graph, learning_rate=0.15
    )

    # Store in SAM system
    SAM_system.relationship_learner = learner

    # Create and start daemon
    daemon = RelationshipLearningDaemon(learner, learning_interval=5.0)
    daemon.start()
    SAM_system.relationship_learning_daemon = daemon

    logger.info("Relationship learning integrated into SAM system!")

    return learner, daemon


if __name__ == "__main__":
    print("🔥 SAM-Grade Hebbian Learning! 🔥")
