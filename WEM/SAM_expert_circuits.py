"""
SAM Expert Circuits - Specialized Cognitive Modules
Multiple expert neural networks working in parallel to handle different aspects of cognition.

Each expert specializes in specific tasks and makes proposals that compete for execution.
This is where distributed intelligence happens!
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Set, Tuple, Optional, Any, Callable
from abc import ABC, abstractmethod
import time
import threading
import logging
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
import random
import json

from SAM_core import Event, Concept, Action, Proposal, Workspace, PerformanceMetrics

logger = logging.getLogger(__name__)


@dataclass
class ExpertConfig:
    """Configuration for expert behavior and constraints"""

    name: str
    wants_events: List[str]  # Event types this expert cares about
    wants_concepts: List[str]  # Concept types this expert wants
    max_events: int = 10
    max_concepts: int = 8
    update_frequency: float = 1.0  # How often to run (seconds)
    confidence_threshold: float = 0.3
    learning_rate: float = 0.01
    specialization_tags: Set[str] = None

    def __post_init__(self):
        if self.specialization_tags is None:
            self.specialization_tags = set()


@dataclass
class ExpertStats:
    """Track expert performance and reliability"""

    proposals_made: int = 0
    proposals_accepted: int = 0
    proposals_successful: int = 0
    avg_confidence: float = 0.5
    avg_execution_time: float = 0.0
    reliability_score: float = 0.5
    last_update: float = 0.0
    context_success: Dict[str, Tuple[int, int]] = None  # context -> (success, total)

    def __post_init__(self):
        if self.context_success is None:
            self.context_success = defaultdict(lambda: (0, 0))

    def update_proposal_made(self, confidence: float):
        """Record new proposal"""
        alpha = 0.1
        self.proposals_made += 1
        self.avg_confidence = alpha * confidence + (1 - alpha) * self.avg_confidence
        self.last_update = time.time()

    def update_proposal_outcome(
        self,
        accepted: bool,
        successful: bool = None,
        context: str = "",
        execution_time: float = 0.0,
    ):
        """Record proposal outcome"""
        if accepted:
            self.proposals_accepted += 1

        if successful:
            self.proposals_successful += 1

        if execution_time > 0:
            alpha = 0.1
            self.avg_execution_time = (
                alpha * execution_time + (1 - alpha) * self.avg_execution_time
            )

        # Update context-specific success rate
        if context and successful is not None:
            current_success, current_total = self.context_success[context]
            new_success = current_success + (1 if successful else 0)
            new_total = current_total + 1
            self.context_success[context] = (new_success, new_total)

        # Update overall reliability
        if self.proposals_accepted > 0:
            self.reliability_score = self.proposals_successful / self.proposals_accepted

    def get_context_reliability(self, context: str) -> float:
        """Get reliability for specific context"""
        success, total = self.context_success[context]
        return success / total if total > 0 else 0.5


class BaseExpert(ABC):
    """
    Base class for all expert circuits.
    Each expert specializes in specific cognitive tasks and makes proposals.
    """

    def __init__(self, config: ExpertConfig):
        self.config = config
        self.stats = ExpertStats()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_active = True
        self.last_run = 0.0

        # Internal state
        self.internal_state = {}
        self.memory = deque(maxlen=100)  # Short-term memory

        logger.info(f"Initialized expert: {config.name}")

    @abstractmethod
    def process_workspace(
        self, workspace: Workspace, context: Dict[str, Any]
    ) -> List[Proposal]:
        """
        Main processing function - analyze workspace and generate proposals.
        This is where the expert's intelligence lives!
        """
        pass

    def filter_workspace(
        self, workspace: Workspace
    ) -> Tuple[List[Event], List[Concept]]:
        """Filter workspace based on expert preferences"""
        relevant_events = []
        relevant_concepts = []

        # Filter events - "any" means accept all event types
        for event in workspace.active_events[-self.config.max_events :]:
            if (not self.config.wants_events or
                "any" in self.config.wants_events or
                event.type in self.config.wants_events):
                relevant_events.append(event)

        # Filter concepts - "any" means accept all concepts
        for concept in workspace.active_concepts[-self.config.max_concepts :]:
            # Accept all if no filter or "any" specified
            if not self.config.wants_concepts or "any" in self.config.wants_concepts:
                relevant_concepts.append(concept)
            else:
                # Otherwise check text representations
                for text_rep in concept.text_representations:
                    if any(
                        want in text_rep.lower() for want in self.config.wants_concepts
                    ):
                        relevant_concepts.append(concept)
                        break

        return relevant_events, relevant_concepts

    def should_run(self) -> bool:
        """Check if expert should run based on frequency settings"""
        current_time = time.time()
        return (current_time - self.last_run) >= self.config.update_frequency

    def update_internal_state(self, key: str, value: Any):
        """Update expert's internal state"""
        self.internal_state[key] = value

    def add_to_memory(self, item: Dict[str, Any]):
        """Add item to expert's short-term memory"""
        item["timestamp"] = time.time()
        self.memory.append(item)

    def get_memory_context(
        self, lookback_seconds: float = 60.0
    ) -> List[Dict[str, Any]]:
        """Get recent memory items within lookback window"""
        cutoff_time = time.time() - lookback_seconds
        return [item for item in self.memory if item.get("timestamp", 0) >= cutoff_time]

    def create_proposal(
        self,
        action: Action,
        confidence: float,
        evidence: Dict[str, Any] = None,
        reasoning: str = "",
    ) -> Proposal:
        """Create and track a proposal"""
        evidence = evidence or {}

        proposal = Proposal(
            expert_id=self.config.name,
            action=action,
            confidence=confidence,
            estimated_cost=action.estimated_cost,
            evidence=evidence,
            reasoning=reasoning,
        )

        self.stats.update_proposal_made(confidence)
        return proposal


class SequencePredictor(BaseExpert):
    """
    Expert that predicts next events based on sequence patterns.
    Uses GRU to model temporal dependencies.
    """

    def __init__(
        self, config: ExpertConfig, embedding_dim: int = 128, hidden_dim: int = 64
    ):
        super().__init__(config)

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        # Neural components
        self.event_encoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1)
        ).to(self.device)

        self.sequence_gru = nn.GRU(
            hidden_dim, hidden_dim, batch_first=True, num_layers=2
        ).to(self.device)

        self.prediction_head = nn.Linear(hidden_dim, embedding_dim).to(self.device)

        # Sequence history
        self.sequence_history = deque(maxlen=50)

        # Training components
        self.optimizer = torch.optim.Adam(
            list(self.event_encoder.parameters())
            + list(self.sequence_gru.parameters())
            + list(self.prediction_head.parameters()),
            lr=config.learning_rate,
        )

    def process_workspace(
        self, workspace: Workspace, context: Dict[str, Any]
    ) -> List[Proposal]:
        """Predict next likely events and propose actions"""
        relevant_events, _ = self.filter_workspace(workspace)

        if len(relevant_events) < 2:
            return []

        proposals = []

        # Update sequence history
        for event in relevant_events:
            if event.embedding is not None:
                self.sequence_history.append(
                    {
                        "embedding": event.embedding,
                        "type": event.type,
                        "timestamp": event.timestamp,
                        "confidence": event.confidence,
                    }
                )

        try:
            # Predict next event
            prediction, confidence = self._predict_next_event()

            if confidence > self.config.confidence_threshold:
                # Create prediction action
                action = Action(
                    type="predict_event",
                    content={
                        "predicted_embedding": prediction,
                        "prediction_confidence": confidence,
                    },
                    intent="sequence_continuation",
                    confidence=confidence,
                    estimated_cost=0.1,
                )

                proposal = self.create_proposal(
                    action=action,
                    confidence=confidence,
                    evidence={
                        "sequence_length": len(self.sequence_history),
                        "recent_events": len(relevant_events),
                    },
                    reasoning=f"Predicted next event based on sequence of {len(self.sequence_history)} events",
                )

                proposals.append(proposal)

        except Exception as e:
            logger.warning(f"SequencePredictor error: {e}")

        return proposals

    def _predict_next_event(self) -> Tuple[np.ndarray, float]:
        """Predict next event embedding and confidence"""
        if len(self.sequence_history) < 3:
            return np.zeros(self.embedding_dim), 0.0

        # Prepare sequence data
        recent_embeddings = [
            item["embedding"] for item in list(self.sequence_history)[-10:]
        ]
        sequence_tensor = (
            torch.FloatTensor(recent_embeddings).unsqueeze(0).to(self.device)
        )

        with torch.no_grad():
            # Encode events
            encoded = self.event_encoder(sequence_tensor)

            # Process sequence
            gru_out, hidden = self.sequence_gru(encoded)

            # Predict next
            prediction = self.prediction_head(gru_out[:, -1, :])
            prediction_np = prediction.cpu().numpy().squeeze()

            # Estimate confidence based on sequence coherence
            coherence_score = self._compute_sequence_coherence(recent_embeddings)
            confidence = min(0.9, coherence_score * 0.8 + 0.1)

            return prediction_np, confidence

    def _compute_sequence_coherence(self, embeddings: List[np.ndarray]) -> float:
        """Compute how coherent/predictable the sequence is"""
        if len(embeddings) < 2:
            return 0.5

        similarities = []
        for i in range(1, len(embeddings)):
            prev_emb = embeddings[i - 1]
            curr_emb = embeddings[i]

            # Cosine similarity
            norm_prev = np.linalg.norm(prev_emb)
            norm_curr = np.linalg.norm(curr_emb)

            if norm_prev > 0 and norm_curr > 0:
                sim = np.dot(prev_emb, curr_emb) / (norm_prev * norm_curr)
                similarities.append(sim)

        return np.mean(similarities) if similarities else 0.5


class ConceptLinker(BaseExpert):
    """
    Expert that identifies and strengthens relationships between concepts.
    Creates conceptual associations based on co-occurrence and similarity.
    """

    def __init__(self, config: ExpertConfig, association_threshold: float = 0.6):
        super().__init__(config)
        self.association_threshold = association_threshold
        self.concept_pairs_seen = defaultdict(int)
        self.relationship_candidates = defaultdict(list)

    def process_workspace(
        self, workspace: Workspace, context: Dict[str, Any]
    ) -> List[Proposal]:
        """Analyze concept co-occurrences and propose relationship creation"""
        _, relevant_concepts = self.filter_workspace(workspace)

        if len(relevant_concepts) < 2:
            return []

        proposals = []

        # Analyze concept pairs
        for i, concept1 in enumerate(relevant_concepts):
            for j, concept2 in enumerate(relevant_concepts[i + 1 :], i + 1):
                if concept1.id != concept2.id:
                    proposals.extend(self._analyze_concept_pair(concept1, concept2))

        # Analyze concept clusters
        if len(relevant_concepts) >= 3:
            cluster_proposals = self._analyze_concept_clusters(relevant_concepts)
            proposals.extend(cluster_proposals)

        return proposals

    def _analyze_concept_pair(
        self, concept1: Concept, concept2: Concept
    ) -> List[Proposal]:
        """Analyze relationship between two concepts"""
        proposals = []

        # Track co-occurrence
        pair_key = tuple(sorted([concept1.id, concept2.id]))
        self.concept_pairs_seen[pair_key] += 1

        # Compute similarity
        similarity = concept1.get_similarity(concept2)

        # Analyze shared contexts
        shared_contexts = concept1.stats["contexts"] & concept2.stats["contexts"]
        context_strength = len(shared_contexts) / max(
            len(concept1.stats["contexts"]), 1
        )

        # Co-occurrence strength
        cooccurrence_strength = min(1.0, self.concept_pairs_seen[pair_key] / 10.0)

        # Overall association strength
        association_strength = (
            similarity * 0.4 + context_strength * 0.3 + cooccurrence_strength * 0.3
        )

        if association_strength > self.association_threshold:
            # Determine relationship type
            relationship_type = self._infer_relationship_type(
                concept1, concept2, similarity, context_strength
            )

            # Create relationship proposal
            action = Action(
                type="create_relationship",
                content={
                    "source_concept": concept1.id,
                    "target_concept": concept2.id,
                    "relationship_type": relationship_type,
                    "strength": association_strength,
                },
                intent="knowledge_structuring",
                confidence=association_strength,
                estimated_cost=0.2,
            )

            proposal = self.create_proposal(
                action=action,
                confidence=association_strength,
                evidence={
                    "similarity": similarity,
                    "shared_contexts": len(shared_contexts),
                    "cooccurrence_count": self.concept_pairs_seen[pair_key],
                    "context_strength": context_strength,
                },
                reasoning=f"Strong association detected: similarity={similarity:.3f}, contexts={len(shared_contexts)}",
            )

            proposals.append(proposal)

        return proposals

    def _infer_relationship_type(
        self,
        concept1: Concept,
        concept2: Concept,
        similarity: float,
        context_strength: float,
    ) -> str:
        """Infer the type of relationship between concepts"""
        # Simple heuristic-based relationship classification

        if similarity > 0.8:
            return "similar_to"
        elif context_strength > 0.7:
            return "co_occurs_with"
        elif (
            len(concept1.text_representations) > 0
            and len(concept2.text_representations) > 0
        ):
            # Check for hierarchical relationships
            text1 = " ".join(concept1.text_representations).lower()
            text2 = " ".join(concept2.text_representations).lower()

            if text2 in text1:
                return "includes"
            elif text1 in text2:
                return "part_of"

        return "related_to"

    def _analyze_concept_clusters(self, concepts: List[Concept]) -> List[Proposal]:
        """Analyze clusters of concepts for emergent relationships"""
        proposals = []

        if len(concepts) < 3:
            return proposals

        # Simple clustering based on similarity
        concept_similarities = []
        for i, concept1 in enumerate(concepts):
            for j, concept2 in enumerate(concepts[i + 1 :], i + 1):
                similarity = concept1.get_similarity(concept2)
                concept_similarities.append((i, j, similarity))

        # Find highly connected concepts (cluster centers)
        concept_connections = defaultdict(list)
        for i, j, sim in concept_similarities:
            if sim > 0.7:
                concept_connections[i].append((j, sim))
                concept_connections[j].append((i, sim))

        # Identify potential cluster centers
        for concept_idx, connections in concept_connections.items():
            if len(connections) >= 2:  # Connected to at least 2 other concepts
                cluster_center = concepts[concept_idx]

                # Propose cluster formation
                action = Action(
                    type="form_concept_cluster",
                    content={
                        "center_concept": cluster_center.id,
                        "connected_concepts": [
                            concepts[idx].id for idx, _ in connections
                        ],
                        "cluster_strength": np.mean([sim for _, sim in connections]),
                    },
                    intent="knowledge_organization",
                    confidence=min(0.8, len(connections) / 5.0),
                    estimated_cost=0.3,
                )

                proposal = self.create_proposal(
                    action=action,
                    confidence=action.confidence,
                    evidence={
                        "num_connections": len(connections),
                        "avg_similarity": np.mean([sim for _, sim in connections]),
                    },
                    reasoning=f"Detected concept cluster around {cluster_center.id}",
                )

                proposals.append(proposal)

        return proposals


class PlannerExpert(BaseExpert):
    """
    High-level planner that creates goal-oriented action sequences.
    Coordinates between different expert proposals and creates coherent plans.
    """

    def __init__(self, config: ExpertConfig, max_plan_length: int = 5):
        super().__init__(config)
        self.max_plan_length = max_plan_length
        self.active_goals = deque(maxlen=10)
        self.plan_history = deque(maxlen=50)

    def process_workspace(
        self, workspace: Workspace, context: Dict[str, Any]
    ) -> List[Proposal]:
        """Create high-level plans based on workspace state and goals"""
        proposals = []

        # Extract goals from workspace
        current_goals = workspace.goals.copy()
        self.active_goals.extend(current_goals)

        if not self.active_goals:
            # Generate implicit goals based on workspace state
            implicit_goals = self._generate_implicit_goals(workspace)
            self.active_goals.extend(implicit_goals)

        # Create plans for active goals
        for goal in list(self.active_goals):
            plan_proposal = self._create_plan_for_goal(goal, workspace, context)
            if plan_proposal:
                proposals.append(plan_proposal)

        return proposals

    def _generate_implicit_goals(self, workspace: Workspace) -> List[str]:
        """Generate implicit goals based on workspace state"""
        goals = []

        # If there are unconnected concepts, goal to connect them
        if len(workspace.active_concepts) >= 2:
            goals.append("connect_related_concepts")

        # If there are incomplete event sequences, goal to complete them
        if len(workspace.active_events) >= 1:
            goals.append("complete_event_sequence")

        # If workspace is getting full, goal to consolidate
        if len(workspace.active_concepts) >= workspace.max_concepts * 0.8:
            goals.append("consolidate_workspace")

        return goals

    def _create_plan_for_goal(
        self, goal: str, workspace: Workspace, context: Dict[str, Any]
    ) -> Optional[Proposal]:
        """Create a plan to achieve the given goal"""

        plan_steps = []
        confidence = 0.6

        if goal == "connect_related_concepts":
            plan_steps = self._plan_concept_connection(workspace)
            confidence = 0.7

        elif goal == "complete_event_sequence":
            plan_steps = self._plan_sequence_completion(workspace)
            confidence = 0.6

        elif goal == "consolidate_workspace":
            plan_steps = self._plan_workspace_consolidation(workspace)
            confidence = 0.8

        else:
            # Generic goal handling
            plan_steps = [
                {"action": "analyze_goal", "target": goal},
                {"action": "gather_resources", "target": "workspace"},
                {"action": "execute_plan", "target": goal},
            ]
            confidence = 0.5

        if not plan_steps:
            return None

        # Create plan action
        action = Action(
            type="execute_plan",
            content={
                "goal": goal,
                "plan_steps": plan_steps,
                "estimated_duration": len(plan_steps) * 2.0,
            },
            intent="goal_achievement",
            confidence=confidence,
            estimated_cost=len(plan_steps) * 0.5,
        )

        proposal = self.create_proposal(
            action=action,
            confidence=confidence,
            evidence={
                "goal_type": goal,
                "plan_length": len(plan_steps),
                "workspace_state": {
                    "num_concepts": len(workspace.active_concepts),
                    "num_events": len(workspace.active_events),
                },
            },
            reasoning=f"Created {len(plan_steps)}-step plan for goal: {goal}",
        )

        return proposal

    def _plan_concept_connection(self, workspace: Workspace) -> List[Dict[str, str]]:
        """Plan to connect related concepts"""
        return [
            {"action": "analyze_concept_similarities", "target": "active_concepts"},
            {"action": "identify_relationship_candidates", "target": "concept_pairs"},
            {"action": "create_concept_relationships", "target": "selected_pairs"},
        ]

    def _plan_sequence_completion(self, workspace: Workspace) -> List[Dict[str, str]]:
        """Plan to complete event sequences"""
        return [
            {"action": "analyze_event_sequence", "target": "active_events"},
            {"action": "predict_next_events", "target": "sequence"},
            {"action": "validate_predictions", "target": "predicted_events"},
        ]

    def _plan_workspace_consolidation(
        self, workspace: Workspace
    ) -> List[Dict[str, str]]:
        """Plan to consolidate workspace"""
        return [
            {"action": "identify_redundant_concepts", "target": "active_concepts"},
            {"action": "merge_similar_concepts", "target": "redundant_concepts"},
            {"action": "strengthen_important_concepts", "target": "core_concepts"},
            {"action": "decay_weak_activations", "target": "weak_concepts"},
        ]


class ExpertCoordinator:
    """
    Coordinates multiple experts, manages proposals, and handles arbitration.
    This is the conductor of the expert orchestra!
    """

    def __init__(self):
        self.experts: Dict[str, BaseExpert] = {}
        self.expert_reliabilities: Dict[str, float] = defaultdict(lambda: 0.5)
        self.proposal_history = deque(maxlen=1000)
        self.execution_results = deque(maxlen=500)

        # Arbitration settings
        self.exploration_rate = 0.1  # Chance to select non-optimal proposal

        logger.info("ExpertCoordinator initialized")

    def register_expert(self, expert: BaseExpert):
        """Register a new expert"""
        self.experts[expert.config.name] = expert
        logger.info(f"Registered expert: {expert.config.name}")

    def process_workspace(
        self, workspace: Workspace, context: Dict[str, Any]
    ) -> List[Proposal]:
        """Run all experts and collect their proposals"""
        all_proposals = []

        for expert_name, expert in self.experts.items():
            if expert.is_active and expert.should_run():
                try:
                    expert_proposals = expert.process_workspace(workspace, context)

                    # Update last run time
                    expert.last_run = time.time()

                    # Add expert reliability to proposals
                    reliability = self.expert_reliabilities[expert_name]
                    for proposal in expert_proposals:
                        proposal.priority = proposal.confidence * reliability

                    all_proposals.extend(expert_proposals)

                except Exception as e:
                    logger.error(f"Expert {expert_name} failed: {e}")
                    expert.is_active = False  # Temporarily deactivate

        # Store proposals in history
        for proposal in all_proposals:
            self.proposal_history.append(
                {
                    "proposal": proposal,
                    "timestamp": time.time(),
                    "workspace_state": self._capture_workspace_state(workspace),
                }
            )

        return all_proposals

    def arbitrate_proposals(
        self, proposals: List[Proposal], context: Dict[str, Any]
    ) -> Optional[Proposal]:
        """Select best proposal using arbitration logic"""
        if not proposals:
            return None

        # Score all proposals
        scored_proposals = []
        for proposal in proposals:
            score = self._score_proposal(proposal, context)
            scored_proposals.append((proposal, score))

        # Sort by score
        scored_proposals.sort(key=lambda x: x[1], reverse=True)

        # Exploration vs exploitation
        if random.random() < self.exploration_rate and len(scored_proposals) > 1:
            # Sometimes pick a non-optimal proposal for exploration
            idx = random.randint(1, min(3, len(scored_proposals) - 1))
            selected = scored_proposals[idx][0]
        else:
            # Pick best proposal
            selected = scored_proposals[0][0]

        logger.info(
            f"Selected proposal from {selected.expert_id}: {selected.action.type}"
        )
        return selected

    def _score_proposal(self, proposal: Proposal, context: Dict[str, Any]) -> float:
        """Score proposal based on multiple factors"""
        expert_name = proposal.expert_id

        # Base score from proposal
        base_score = proposal.get_score(self.expert_reliabilities[expert_name])

        # Context-specific expert performance
        if expert_name in self.experts:
            expert = self.experts[expert_name]
            context_reliability = expert.stats.get_context_reliability(
                context.get("current_focus", "general")
            )
            base_score *= context_reliability

        # Recent success rate
        recent_performance = self._get_recent_expert_performance(expert_name)
        base_score *= 0.5 + recent_performance * 0.5

        # Diversity bonus (prefer different types of actions)
        diversity_bonus = self._compute_diversity_bonus(proposal)
        base_score += diversity_bonus

        return base_score

    def _get_recent_expert_performance(
        self, expert_name: str, lookback_seconds: float = 300.0
    ) -> float:
        """Get recent performance for expert"""
        cutoff_time = time.time() - lookback_seconds

        recent_results = [
            result
            for result in self.execution_results
            if (
                result.get("timestamp", 0) >= cutoff_time
                and result.get("expert_id") == expert_name
            )
        ]

        if not recent_results:
            return 0.5  # Default performance

        successes = sum(1 for result in recent_results if result.get("success", False))
        return successes / len(recent_results)

    def _compute_diversity_bonus(self, proposal: Proposal) -> float:
        """Compute bonus for action diversity"""
        recent_actions = [
            entry["proposal"].action.type for entry in list(self.proposal_history)[-10:]
        ]

        if not recent_actions:
            return 0.0

        # Bonus for less common action types
        action_count = recent_actions.count(proposal.action.type)
        diversity_bonus = max(0.0, 0.1 * (1.0 - action_count / len(recent_actions)))

        return diversity_bonus

    def update_expert_performance(
        self, expert_id: str, proposal: Proposal, execution_result: Dict[str, Any]
    ):
        """Update expert performance based on execution results"""
        success = execution_result.get("success", False)
        execution_time = execution_result.get("execution_time", 0.0)
        context = execution_result.get("context", "general")

        # Update expert stats
        if expert_id in self.experts:
            expert = self.experts[expert_id]
            expert.stats.update_proposal_outcome(
                accepted=True,
                successful=success,
                context=context,
                execution_time=execution_time,
            )

        # Update overall reliability with exponential moving average
        alpha = 0.1
        current_reliability = self.expert_reliabilities[expert_id]
        new_reliability = (
            alpha * (1.0 if success else 0.0) + (1 - alpha) * current_reliability
        )
        self.expert_reliabilities[expert_id] = new_reliability

        # Store result
        self.execution_results.append(
            {
                "expert_id": expert_id,
                "success": success,
                "execution_time": execution_time,
                "context": context,
                "timestamp": time.time(),
            }
        )

        logger.debug(f"Updated {expert_id} performance: {new_reliability:.3f}")

    def _capture_workspace_state(self, workspace: Workspace) -> Dict[str, Any]:
        """Capture current workspace state for logging"""
        return {
            "num_events": len(workspace.active_events),
            "num_concepts": len(workspace.active_concepts),
            "num_hypotheses": len(workspace.hypotheses),
            "num_goals": len(workspace.goals),
            "focus_strength": sum(workspace.focus_strength.values()),
        }

    def get_expert_statistics(self) -> Dict[str, Any]:
        """Get comprehensive expert statistics"""
        stats = {
            "num_experts": len(self.experts),
            "active_experts": sum(1 for e in self.experts.values() if e.is_active),
            "expert_reliabilities": dict(self.expert_reliabilities),
            "total_proposals": len(self.proposal_history),
            "expert_details": {},
        }

        for name, expert in self.experts.items():
            stats["expert_details"][name] = {
                "is_active": expert.is_active,
                "proposals_made": expert.stats.proposals_made,
                "proposals_accepted": expert.stats.proposals_accepted,
                "reliability_score": expert.stats.reliability_score,
                "avg_confidence": expert.stats.avg_confidence,
                "last_run": expert.last_run,
            }

        return stats


# Test and demonstration
if __name__ == "__main__":
    print("🔥 SAM EXPERT CIRCUITS SYSTEM ACTIVATED! 🔥")

    # Create expert configurations
    sequence_config = ExpertConfig(
        name="sequence_predictor",
        wants_events=["utterance", "phrase"],
        wants_concepts=["linguistic"],
        max_events=8,
        max_concepts=5,
        update_frequency=0.5,
    )

    linker_config = ExpertConfig(
        name="concept_linker",
        wants_events=["utterance"],
        wants_concepts=["any"],
        max_events=5,
        max_concepts=10,
        update_frequency=1.0,
    )

    planner_config = ExpertConfig(
        name="planner",
        wants_events=["any"],
        wants_concepts=["any"],
        max_events=10,
        max_concepts=8,
        update_frequency=2.0,
    )

    # Create experts
    sequence_expert = SequencePredictor(sequence_config)
    linker_expert = ConceptLinker(linker_config)
    planner_expert = PlannerExpert(planner_config)

    # Create coordinator
    coordinator = ExpertCoordinator()
    coordinator.register_expert(sequence_expert)
    coordinator.register_expert(linker_expert)
    coordinator.register_expert(planner_expert)

    # Create test workspace
    from SAM_core import Workspace, Event, Concept

    workspace = Workspace()

    # Add test events
    test_event = Event(
        type="utterance", text="Testing expert system", embedding=np.random.rand(128)
    )
    workspace.add_event(test_event)

    # Add test concepts
    test_concept1 = Concept(
        id="test_concept_1",
        embedding=np.random.rand(128),
        text_representations=["machine learning"],
    )
    test_concept2 = Concept(
        id="test_concept_2",
        embedding=np.random.rand(128),
        text_representations=["artificial intelligence"],
    )

    workspace.add_concept(test_concept1)
    workspace.add_concept(test_concept2)
    workspace.goals.append("connect_related_concepts")

    print(f"\n🧪 TESTING EXPERT PROCESSING:")
    print(
        f"Workspace: {len(workspace.active_events)} events, {len(workspace.active_concepts)} concepts"
    )

    # Process workspace
    context = {"current_focus": "learning", "session_id": "test_1"}
    proposals = coordinator.process_workspace(workspace, context)

    print(f"\n📋 GENERATED {len(proposals)} PROPOSALS:")
    for i, proposal in enumerate(proposals):
        print(
            f"  {i + 1}. {proposal.expert_id}: {proposal.action.type} (conf: {proposal.confidence:.3f})"
        )
        print(f"     Reasoning: {proposal.reasoning}")

    # Test arbitration
    if proposals:
        selected = coordinator.arbitrate_proposals(proposals, context)
        if selected:
            print(f"\n🎯 SELECTED: {selected.expert_id} - {selected.action.type}")

            # Simulate execution result
            fake_result = {
                "success": True,
                "execution_time": 0.15,
                "context": "learning",
            }
            coordinator.update_expert_performance(
                selected.expert_id, selected, fake_result
            )

    # Print expert statistics
    print(f"\n📊 EXPERT STATISTICS:")
    stats = coordinator.get_expert_statistics()
    for expert_name, details in stats["expert_details"].items():
        print(f"  {expert_name}:")
        print(f"    Active: {details['is_active']}")
        print(f"    Proposals: {details['proposals_made']}")
        print(f"    Reliability: {details['reliability_score']:.3f}")
        print(f"    Avg Confidence: {details['avg_confidence']:.3f}")

    print("\n🚀 Expert Circuits ready for distributed cognition!")
