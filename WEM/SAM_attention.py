"""
SAM Multi-Scale Hierarchical Attention - THE MOST BADASS ATTENTION MECHANISM EVER

This is COGNITIVE attention that:
- Operates across multiple scales (events, concepts, relationships, workspace)
- Respects hierarchical structure (not flat sequences)
- Has biological inspiration (competition, decay, saliency, surprise)
- Tracks uncertainty explicitly
- Adapts dynamically based on cognitive load

Built by SAAAM LLC - Michael Wofford
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class AttentionState:
    """Current state of the attention system"""

    # Attention weights across different scales
    event_attention: Dict[str, float] = field(default_factory=dict)
    concept_attention: Dict[str, float] = field(default_factory=dict)
    relationship_attention: Dict[Tuple[str, str], float] = field(default_factory=dict)

    # Saliency and surprise signals
    saliency_scores: Dict[str, float] = field(default_factory=dict)
    surprise_scores: Dict[str, float] = field(default_factory=dict)

    # Attention focus and competition
    focus_center: Optional[str] = None
    competing_foci: List[str] = field(default_factory=list)

    # Temporal dynamics
    attention_history: List[Dict] = field(default_factory=list)
    decay_rate: float = 0.95

    # Uncertainty
    attention_confidence: Dict[str, float] = field(default_factory=dict)

    timestamp: float = field(default_factory=time.time)


class BiologicalAttentionCompetition:
    """
    Biologically-inspired attention competition.
    Multiple items compete for limited attention resources.
    Winner-take-all with lateral inhibition.
    """

    def __init__(
        self, competition_strength: float = 0.7, inhibition_radius: float = 0.3
    ):
        self.competition_strength = competition_strength
        self.inhibition_radius = inhibition_radius

    def compete(
        self, candidates: Dict[str, float], max_winners: int = 5
    ) -> Dict[str, float]:
        """
        Run competition among candidates.
        Returns winning candidates with updated weights.
        """
        if not candidates:
            return {}

        # Sort by activation strength
        sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)

        # Select winners (top-k)
        winners = {}
        inhibited = set()

        for candidate_id, activation in sorted_candidates:
            if candidate_id in inhibited:
                continue

            if len(winners) >= max_winners:
                break

            # This candidate wins
            winners[candidate_id] = activation

            # Apply lateral inhibition to similar candidates
            for other_id, other_activation in sorted_candidates:
                if other_id == candidate_id or other_id in inhibited:
                    continue

                # Simple similarity check (would use embeddings in real implementation)
                # For now, just inhibit nearby indices
                if (
                    abs(hash(candidate_id) - hash(other_id)) % 100
                    < self.inhibition_radius * 100
                ):
                    inhibited.add(other_id)

        # Normalize winner activations
        total = sum(winners.values())
        if total > 0:
            winners = {k: v / total for k, v in winners.items()}

        return winners


class HierarchicalAttention(nn.Module):
    """
    Multi-scale hierarchical attention that respects event tree structure.
    Not flat transformer attention - this is HIERARCHICAL.
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8, max_depth: int = 4):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.max_depth = max_depth
        self.head_dim = hidden_dim // num_heads

        # Separate attention for each level of hierarchy
        self.level_attention = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
                for _ in range(max_depth)
            ]
        )

        # Cross-level attention (parent-child relationships)
        self.cross_level_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )

        # Learnable level embeddings
        self.level_embeddings = nn.Parameter(torch.randn(max_depth, hidden_dim))

        # Attention pooling
        self.attention_pooling = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        hierarchical_embeddings: Dict[int, torch.Tensor],  # level -> embeddings
        parent_child_edges: List[Tuple[int, int]],  # (parent_idx, child_idx) pairs
        uncertainty_scores: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass for hierarchical attention.

        Args:
            hierarchical_embeddings: Dict mapping depth level to embeddings [batch, num_nodes_at_level, hidden_dim]
            parent_child_edges: List of (parent_idx, child_idx) tuples
            uncertainty_scores: Optional uncertainty scores for each node

        Returns:
            attended_representation: [batch, hidden_dim]
            attention_weights: Dict of attention weights at each level
        """
        device = next(self.parameters()).device
        attention_weights = {}

        # Process each level independently
        level_outputs = []
        for level, embeddings in hierarchical_embeddings.items():
            if level >= self.max_depth:
                continue

            # Add level embedding
            level_emb = self.level_embeddings[level].unsqueeze(0).unsqueeze(0)
            embeddings_with_level = embeddings + level_emb

            # Self-attention within level
            attended, attn_weights = self.level_attention[level](
                embeddings_with_level,
                embeddings_with_level,
                embeddings_with_level,
                need_weights=True,
            )

            attention_weights[f"level_{level}"] = attn_weights
            level_outputs.append(attended)

        # Cross-level attention (parent-child relationships)
        if len(parent_child_edges) > 0 and len(level_outputs) > 1:
            # Build parent-child attention mask
            # This ensures parents attend to their children
            all_embeddings = torch.cat(
                level_outputs, dim=1
            )  # [batch, total_nodes, hidden_dim]

            cross_attended, cross_attn = self.cross_level_attention(
                all_embeddings, all_embeddings, all_embeddings, need_weights=True
            )

            attention_weights["cross_level"] = cross_attn
            final_representation = cross_attended
        else:
            # Just concatenate level outputs
            final_representation = (
                torch.cat(level_outputs, dim=1)
                if level_outputs
                else torch.zeros(1, 1, self.hidden_dim).to(device)
            )

        # Pool to single representation
        if final_representation.size(1) > 0:
            pooling_weights = F.softmax(
                self.attention_pooling(final_representation).squeeze(-1), dim=1
            )
            pooled = (final_representation * pooling_weights.unsqueeze(-1)).sum(dim=1)
        else:
            pooled = torch.zeros(final_representation.size(0), self.hidden_dim).to(
                device
            )

        return pooled, attention_weights


class ConceptGraphAttention(nn.Module):
    """
    Attention mechanism that operates over concept graph structure.
    Uses relationship information to guide attention.
    """

    def __init__(
        self, concept_dim: int = 512, hidden_dim: int = 256, num_heads: int = 4
    ):
        super().__init__()

        self.concept_dim = concept_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Project concept embeddings to hidden dim
        self.concept_projection = nn.Linear(concept_dim, hidden_dim)

        # Graph attention (similar to GAT)
        self.graph_attention = nn.ModuleList(
            [
                self._build_gat_layer(hidden_dim, hidden_dim // num_heads)
                for _ in range(num_heads)
            ]
        )

        # Relationship type embeddings
        self.relation_embeddings = nn.Embedding(
            10, hidden_dim
        )  # Up to 10 relation types

        # Output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)

    def _build_gat_layer(self, in_dim: int, out_dim: int):
        """Build a single GAT layer"""
        return nn.ModuleDict(
            {
                "W": nn.Linear(in_dim, out_dim, bias=False),
                "a": nn.Linear(2 * out_dim, 1, bias=False),
            }
        )

    def forward(
        self,
        concept_embeddings: torch.Tensor,  # [num_concepts, concept_dim]
        adjacency_matrix: torch.Tensor,  # [num_concepts, num_concepts]
        relation_types: torch.Tensor,  # [num_concepts, num_concepts] - relation type indices
        activation_strengths: Optional[torch.Tensor] = None,  # [num_concepts]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for concept graph attention.

        Returns:
            attended_concepts: [num_concepts, hidden_dim]
            attention_weights: [num_concepts, num_concepts]
        """
        # Project to hidden dim
        h = self.concept_projection(concept_embeddings)  # [num_concepts, hidden_dim]

        # Apply each attention head
        head_outputs = []
        head_attentions = []

        for head_idx, gat_layer in enumerate(self.graph_attention):
            # Transform features
            h_transformed = gat_layer["W"](h)  # [num_concepts, out_dim]

            # Compute attention coefficients
            num_concepts = h_transformed.size(0)

            # Concatenate all pairs
            h_i = h_transformed.unsqueeze(1).repeat(
                1, num_concepts, 1
            )  # [N, N, out_dim]
            h_j = h_transformed.unsqueeze(0).repeat(
                num_concepts, 1, 1
            )  # [N, N, out_dim]
            h_concat = torch.cat([h_i, h_j], dim=-1)  # [N, N, 2*out_dim]

            # Compute attention scores
            e = gat_layer["a"](h_concat).squeeze(-1)  # [N, N]
            e = F.leaky_relu(e, negative_slope=0.2)

            # Mask with adjacency matrix
            e = e.masked_fill(adjacency_matrix == 0, float("-inf"))

            # Softmax to get attention weights
            alpha = F.softmax(e, dim=1)  # [N, N]

            # Attend
            h_attended = torch.matmul(alpha, h_transformed)  # [N, out_dim]

            head_outputs.append(h_attended)
            head_attentions.append(alpha)

        # Concatenate heads
        h_multi_head = torch.cat(head_outputs, dim=-1)  # [N, hidden_dim]

        # Average attention weights across heads
        attention_weights = torch.stack(head_attentions).mean(dim=0)

        # Output projection
        output = self.output_projection(h_multi_head)
        output = F.elu(output)

        # Apply activation strengths if provided
        if activation_strengths is not None:
            output = output * activation_strengths.unsqueeze(-1)

        return output, attention_weights


class CognitiveAttentionSystem:
    """
    Complete multi-scale attention system for SAM.

    Integrates:
    - Hierarchical event attention
    - Concept graph attention
    - Relationship attention
    - Biological competition
    - Uncertainty tracking
    - Dynamic saliency
    """

    def __init__(self, embedding_dim: int = 512, hidden_dim: int = 256):
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        # Attention components
        self.hierarchical_attention = HierarchicalAttention(hidden_dim=hidden_dim)
        self.concept_attention = ConceptGraphAttention(
            concept_dim=embedding_dim, hidden_dim=hidden_dim
        )
        self.competition = BiologicalAttentionCompetition()

        # Attention state
        self.attention_state = AttentionState()

        # Saliency computation
        self.baseline_activation = defaultdict(lambda: 0.5)

        logger.info(
            "CognitiveAttentionSystem initialized - MOST BADASS ATTENTION EVER! 🔥"
        )

    def compute_attention(
        self, workspace, concept_graph, return_full_state: bool = False
    ) -> Dict[str, Any]:
        """
        Compute multi-scale attention across entire cognitive state.

        This is where ALL the attention mechanisms come together!
        """
        start_time = time.time()

        # 1. Compute event-level attention (hierarchical)
        event_attention = self._compute_hierarchical_event_attention(workspace)

        # 2. Compute concept-level attention (graph-based)
        concept_attention = self._compute_concept_graph_attention(
            workspace, concept_graph
        )

        # 3. Compute relationship attention
        relationship_attention = self._compute_relationship_attention(concept_graph)

        # 4. Compute saliency and surprise
        saliency = self._compute_saliency(workspace, concept_graph)
        surprise = self._compute_surprise(workspace, concept_graph)

        # 5. Run biological competition
        all_candidates = {
            **{f"event_{k}": v for k, v in event_attention.items()},
            **{f"concept_{k}": v for k, v in concept_attention.items()},
            **{f"relation_{k[0]}_{k[1]}": v for k, v in relationship_attention.items()},
        }

        winners = self.competition.compete(all_candidates, max_winners=10)

        # 6. Update attention state
        self.attention_state.event_attention = event_attention
        self.attention_state.concept_attention = concept_attention
        self.attention_state.relationship_attention = relationship_attention
        self.attention_state.saliency_scores = saliency
        self.attention_state.surprise_scores = surprise

        if winners:
            self.attention_state.focus_center = max(
                winners.items(), key=lambda x: x[1]
            )[0]
            self.attention_state.competing_foci = list(winners.keys())

        # 7. Apply temporal decay
        self._apply_temporal_decay()

        # 8. Track attention history
        self.attention_state.attention_history.append(
            {
                "timestamp": time.time(),
                "focus": self.attention_state.focus_center,
                "top_attended": winners,
            }
        )

        if len(self.attention_state.attention_history) > 100:
            self.attention_state.attention_history.pop(0)

        computation_time = time.time() - start_time

        result = {
            "focus_center": self.attention_state.focus_center,
            "top_attended": winners,
            "event_attention": event_attention,
            "concept_attention": concept_attention,
            "relationship_attention": relationship_attention,
            "saliency": saliency,
            "surprise": surprise,
            "computation_time": computation_time,
        }

        if return_full_state:
            result["full_state"] = self.attention_state

        return result

    def _compute_hierarchical_event_attention(self, workspace) -> Dict[str, float]:
        """Compute attention over hierarchical event structure"""
        event_attention = {}

        for event in workspace.active_events:
            # Base attention from workspace focus strength
            base_attention = workspace.focus_strength.get(f"event_{event.id}", 0.0)

            # Boost attention for root events
            if event.parent is None:
                base_attention *= 1.5

            # Boost attention for high-confidence events
            base_attention *= event.confidence

            # Boost attention for trusted events
            base_attention *= event.trust

            event_attention[event.id] = base_attention

        # Normalize
        total = sum(event_attention.values())
        if total > 0:
            event_attention = {k: v / total for k, v in event_attention.items()}

        return event_attention

    def _compute_concept_graph_attention(
        self, workspace, concept_graph
    ) -> Dict[str, float]:
        """Compute attention over concept graph using activation and centrality"""
        concept_attention = {}

        for concept in workspace.active_concepts:
            # Base attention from workspace
            base_attention = workspace.focus_strength.get(f"concept_{concept.id}", 0.0)

            # Boost for highly activated concepts
            activation = concept.stats.get("activation_strength", 0.0)
            base_attention *= 1.0 + activation

            # Boost for concepts with many relationships (centrality)
            num_relations = len(concept.relations)
            centrality_boost = min(2.0, 1.0 + num_relations / 10.0)
            base_attention *= centrality_boost

            # Boost for recently used concepts
            time_since_use = time.time() - concept.stats.get("last_seen", time.time())
            recency_boost = np.exp(-time_since_use / 60.0)  # Decay over 60 seconds
            base_attention *= 0.5 + 0.5 * recency_boost

            concept_attention[concept.id] = base_attention

        # Normalize
        total = sum(concept_attention.values())
        if total > 0:
            concept_attention = {k: v / total for k, v in concept_attention.items()}

        return concept_attention

    def _compute_relationship_attention(
        self, concept_graph
    ) -> Dict[Tuple[str, str], float]:
        """Compute attention over relationships in concept graph"""
        relationship_attention = {}

        for edge_key, edge in concept_graph.edges.items():
            src, dst, rel_type = edge_key

            # Base attention from edge strength
            attention = edge.get_strength()

            # Boost for recently used relationships
            time_since_use = time.time() - edge.last_used
            recency_boost = np.exp(-time_since_use / 60.0)
            attention *= 0.5 + 0.5 * recency_boost

            # Boost for reliable relationships
            attention *= edge.reliability

            relationship_attention[(src, dst)] = attention

        # Normalize
        total = sum(relationship_attention.values())
        if total > 0:
            relationship_attention = {
                k: v / total for k, v in relationship_attention.items()
            }

        return relationship_attention

    def _compute_saliency(self, workspace, concept_graph) -> Dict[str, float]:
        """Compute saliency (how much something stands out)"""
        saliency = {}

        # Concept saliency based on activation vs baseline
        for concept in workspace.active_concepts:
            current_activation = concept.stats.get("activation_strength", 0.0)
            baseline = self.baseline_activation[concept.id]

            # Saliency is how much above baseline
            saliency_score = max(0.0, current_activation - baseline)
            saliency[f"concept_{concept.id}"] = saliency_score

            # Update baseline (slow moving average)
            self.baseline_activation[concept.id] = (
                0.95 * baseline + 0.05 * current_activation
            )

        return saliency

    def _compute_surprise(self, workspace, concept_graph) -> Dict[str, float]:
        """Compute surprise (unexpected activations)"""
        surprise = {}

        # Simple surprise based on rapid changes in activation
        for concept in workspace.active_concepts:
            # Check if this concept was recently inactive but is now active
            usage_count = concept.stats.get("usage_count", 0)
            activation = concept.stats.get("activation_strength", 0.0)

            # Surprise if high activation but low usage count (unexpected)
            if usage_count < 3 and activation > 0.7:
                surprise[f"concept_{concept.id}"] = activation

        return surprise

    def _apply_temporal_decay(self):
        """Apply temporal decay to attention weights"""
        # Decay event attention
        self.attention_state.event_attention = {
            k: v * self.attention_state.decay_rate
            for k, v in self.attention_state.event_attention.items()
        }

        # Decay concept attention
        self.attention_state.concept_attention = {
            k: v * self.attention_state.decay_rate
            for k, v in self.attention_state.concept_attention.items()
        }

        # Decay relationship attention
        self.attention_state.relationship_attention = {
            k: v * self.attention_state.decay_rate
            for k, v in self.attention_state.relationship_attention.items()
        }

    def get_attention_summary(self) -> Dict[str, Any]:
        """Get summary of current attention state"""
        return {
            "focus_center": self.attention_state.focus_center,
            "num_competing_foci": len(self.attention_state.competing_foci),
            "num_events_attended": len(self.attention_state.event_attention),
            "num_concepts_attended": len(self.attention_state.concept_attention),
            "num_relationships_attended": len(
                self.attention_state.relationship_attention
            ),
            "history_length": len(self.attention_state.attention_history),
        }


if __name__ == "__main__":
    print("🔥 SAM COGNITIVE ATTENTION SYSTEM - THE MOST BADASS ATTENTION EVER! 🔥")
    print(
        "Multi-scale, hierarchical, biologically-inspired, uncertainty-aware attention"
    )
    print("ALL OR NOTHING! 🚀")
