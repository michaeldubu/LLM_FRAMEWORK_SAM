"""
SAM Concept Graph - Persistent Memory Core
The brain of SAM - dynamic knowledge storage that grows and evolves!

This graph stores concepts and relationships with intelligent merging,
promotion policies, and continuous learning. No static knowledge bases here!
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Set, Tuple, Optional, Any, Callable
from collections import defaultdict, Counter
import time
import threading
import pickle
import sqlite3
import json
from dataclasses import asdict
import logging
from concurrent.futures import ThreadPoolExecutor
import heapq
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

from SAM_core import Concept, Edge, Event, PerformanceMetrics

logger = logging.getLogger(__name__)


class ConceptPrototype:
    """
    Temporary concept candidate before promotion to full concept.
    Tracks usage and contexts to determine if it should become a real concept.
    """

    def __init__(self, text: str, embedding: np.ndarray):
        self.text = text
        self.embedding = embedding
        self.count = 1
        self.contexts = set()
        self.co_occurrences = defaultdict(int)
        self.first_seen = time.time()
        self.last_seen = time.time()

    def update(self, context_id: str, co_concepts: List[str]):
        """Update prototype with new occurrence"""
        self.count += 1
        self.contexts.add(context_id)
        self.last_seen = time.time()

        for concept in co_concepts:
            self.co_occurrences[concept] += 1

    def should_promote(
        self, min_count: int = 3, min_contexts: int = 2, min_diversity: float = 0.5
    ) -> bool:
        """Check if prototype should be promoted to concept"""
        if self.count < min_count or len(self.contexts) < min_contexts:
            return False

        # Check diversity of co-occurrences
        if self.co_occurrences:
            max_co = max(self.co_occurrences.values())
            diversity = 1.0 - (max_co / self.count)
            return diversity >= min_diversity

        return True


class ConceptGraph:
    """
    Dynamic concept graph with intelligent growth and relationship management.
    This is where knowledge lives and evolves!
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        similarity_threshold: float = 0.85,
        merge_threshold: float = 0.92,
        max_concepts: int = 100000,
    ):
        self.embedding_dim = embedding_dim
        self.similarity_threshold = similarity_threshold
        self.merge_threshold = merge_threshold
        self.max_concepts = max_concepts

        # Core storage
        self.concepts: Dict[str, Concept] = {}
        self.edges: Dict[Tuple[str, str, str], Edge] = {}  # (src, dst, type) -> Edge
        self.prototypes: Dict[str, ConceptPrototype] = {}

        # Indexing for efficient search
        self.embedding_index = None  # Will store concept embeddings
        self.concept_ids = []  # Ordered list for indexing

        # Graph structure for traversal
        self.graph = nx.DiGraph()

        # Performance tracking
        self.performance_metrics = PerformanceMetrics()

        # Threading for background operations
        self.consolidation_thread = None
        self.consolidation_running = False
        self.lock = threading.RLock()

        # Configuration
        self.config = {
            "edge_staleness_threshold": 3600.0,  # 1 hour
            "concept_merge_interval": 300.0,  # 5 minutes
            "prototype_promotion_interval": 60.0,  # 1 minute
            "max_edges_per_concept": 50,
            "learning_rate": 0.1,
        }

        logger.info("ConceptGraph initialized - ready for knowledge evolution! 🧠")

    def add_concept(
        self,
        concept_id: str,
        embedding: np.ndarray,
        text_representation: str = "",
        context: str = "",
    ) -> Concept:
        """Add or update concept in the graph"""
        with self.lock:
            if concept_id in self.concepts:
                # Update existing concept
                concept = self.concepts[concept_id]
                concept.activate(strength=1.0)
                if (
                    text_representation
                    and text_representation not in concept.text_representations
                ):
                    concept.text_representations.append(text_representation)
                if context:
                    concept.stats["contexts"].add(context)
            else:
                # Create new concept
                concept = Concept(
                    id=concept_id,
                    embedding=embedding.copy(),
                    text_representations=[text_representation]
                    if text_representation
                    else [],
                )
                concept.stats["contexts"].add(context)

                self.concepts[concept_id] = concept
                self.graph.add_node(concept_id)
                self._update_embedding_index()

                self.performance_metrics.concepts_created += 1
                logger.info(
                    f"Created concept: {concept_id} ({text_representation[:50]})"
                )

        return concept

    def add_prototype(
        self,
        text: str,
        embedding: np.ndarray,
        context_id: str,
        co_concepts: List[str] = None,
    ) -> bool:
        """Add or update concept prototype"""
        prototype_id = self._generate_prototype_id(text)
        co_concepts = co_concepts or []

        with self.lock:
            if prototype_id in self.prototypes:
                self.prototypes[prototype_id].update(context_id, co_concepts)
            else:
                self.prototypes[prototype_id] = ConceptPrototype(text, embedding)
                self.prototypes[prototype_id].contexts.add(context_id)

        # Check for promotion
        if self.prototypes[prototype_id].should_promote():
            self._promote_prototype(prototype_id)
            return True

        return False

    def _promote_prototype(self, prototype_id: str):
        """Promote prototype to full concept"""
        prototype = self.prototypes[prototype_id]

        # Create concept from prototype
        concept_id = f"concept_{int(time.time() * 1000)}"
        concept = self.add_concept(
            concept_id=concept_id,
            embedding=prototype.embedding,
            text_representation=prototype.text,
            context=f"promoted_from_{prototype_id}",
        )

        # Add relationships based on co-occurrences
        for co_concept_id, count in prototype.co_occurrences.items():
            if co_concept_id in self.concepts:
                strength = min(1.0, count / 10.0)  # Normalize strength
                self.add_relationship(
                    concept_id, co_concept_id, "co_occurrence", strength
                )

        # Remove prototype
        del self.prototypes[prototype_id]

        logger.info(f"Promoted prototype to concept: {concept_id}")

    def add_relationship(
        self,
        src_id: str,
        dst_id: str,
        relation_type: str,
        strength: float = 1.0,
        evidence: Dict[str, Any] = None,
    ) -> Edge:
        """Add or strengthen relationship between concepts"""
        if src_id not in self.concepts or dst_id not in self.concepts:
            return None

        edge_key = (src_id, dst_id, relation_type)
        evidence = evidence or {}

        with self.lock:
            if edge_key in self.edges:
                # Update existing edge
                edge = self.edges[edge_key]
                edge.update_support(
                    positive=True, learning_rate=self.config["learning_rate"]
                )
                edge.weight = min(1.0, edge.weight + strength * 0.1)
            else:
                # Create new edge
                edge = Edge(
                    src=src_id,
                    dst=dst_id,
                    type=relation_type,
                    weight=strength,
                    support_pos=1,
                    reliability=0.5,
                )

                self.edges[edge_key] = edge
                self.graph.add_edge(src_id, dst_id, type=relation_type, weight=strength)

                # Update concept relations
                self.concepts[src_id].add_relation(relation_type, dst_id)

                self.performance_metrics.edges_created += 1
                logger.debug(f"Created edge: {src_id} -[{relation_type}]-> {dst_id}")

        return edge

    def find_similar_concepts(
        self, query_embedding: np.ndarray, k: int = 5, min_similarity: float = 0.3
    ) -> List[Tuple[str, float]]:
        """Find concepts similar to query embedding"""
        if not self.concepts or self.embedding_index is None:
            return []

        # Compute similarities
        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            return []

        query_embedding = query_embedding / query_norm
        similarities = cosine_similarity([query_embedding], self.embedding_index)[0]

        # Get top-k similar concepts above threshold
        concept_similarities = [
            (self.concept_ids[i], similarities[i])
            for i in range(len(self.concept_ids))
            if similarities[i] >= min_similarity
        ]

        concept_similarities.sort(key=lambda x: x[1], reverse=True)
        return concept_similarities[:k]

    def get_neighbors(
        self,
        concept_id: str,
        relation_types: List[str] = None,
        k: int = 10,
        min_weight: float = 0.1,
    ) -> List[Tuple[str, str, float]]:
        """Get neighboring concepts through relationships"""
        if concept_id not in self.concepts:
            return []

        neighbors = []
        concept = self.concepts[concept_id]

        for relation_type, related_ids in concept.relations.items():
            if relation_types and relation_type not in relation_types:
                continue

            for related_id in related_ids:
                edge_key = (concept_id, related_id, relation_type)
                if edge_key in self.edges:
                    edge = self.edges[edge_key]
                    if edge.get_strength() >= min_weight:
                        neighbors.append(
                            (related_id, relation_type, edge.get_strength())
                        )

        # Sort by strength and return top-k
        neighbors.sort(key=lambda x: x[2], reverse=True)
        return neighbors[:k]

    def merge_concepts(
        self,
        concept1_id: str,
        concept2_id: str,
        merge_strategy: str = "weighted_average",
    ) -> str:
        """Merge two similar concepts into one"""
        if concept1_id not in self.concepts or concept2_id not in self.concepts:
            return None

        with self.lock:
            concept1 = self.concepts[concept1_id]
            concept2 = self.concepts[concept2_id]

            # Create merged concept
            if merge_strategy == "weighted_average":
                weight1 = concept1.stats["usage_count"]
                weight2 = concept2.stats["usage_count"]
                total_weight = weight1 + weight2

                if total_weight > 0:
                    merged_embedding = (
                        concept1.embedding * weight1 + concept2.embedding * weight2
                    ) / total_weight
                else:
                    merged_embedding = (concept1.embedding + concept2.embedding) / 2
            else:
                merged_embedding = (concept1.embedding + concept2.embedding) / 2

            # Create new merged concept
            merged_id = f"merged_{concept1_id}_{concept2_id}_{int(time.time())}"
            merged_concept = Concept(
                id=merged_id,
                embedding=merged_embedding,
                text_representations=concept1.text_representations
                + concept2.text_representations,
            )

            # Merge statistics
            merged_concept.stats["usage_count"] = (
                concept1.stats["usage_count"] + concept2.stats["usage_count"]
            )
            merged_concept.stats["contexts"] = (
                concept1.stats["contexts"] | concept2.stats["contexts"]
            )
            merged_concept.stats["confidence"] = max(
                concept1.stats["confidence"], concept2.stats["confidence"]
            )

            # Merge relationships
            for relation_type, targets in concept1.relations.items():
                for target in targets:
                    merged_concept.add_relation(relation_type, target)

            for relation_type, targets in concept2.relations.items():
                for target in targets:
                    merged_concept.add_relation(relation_type, target)

            # Add merged concept
            self.concepts[merged_id] = merged_concept
            self.graph.add_node(merged_id)

            # Update edges to point to merged concept
            self._redirect_edges_to_merged_concept(
                [concept1_id, concept2_id], merged_id
            )

            # Remove old concepts
            self._remove_concept(concept1_id)
            self._remove_concept(concept2_id)

            self.performance_metrics.concepts_merged += 1
            logger.info(f"Merged concepts {concept1_id} + {concept2_id} -> {merged_id}")

            return merged_id

    def _redirect_edges_to_merged_concept(
        self, old_concept_ids: List[str], new_concept_id: str
    ):
        """Redirect all edges from old concepts to new merged concept"""
        edges_to_update = []
        edges_to_remove = []

        for edge_key, edge in self.edges.items():
            src, dst, rel_type = edge_key

            # Check if edge involves old concepts
            new_src = new_concept_id if src in old_concept_ids else src
            new_dst = new_concept_id if dst in old_concept_ids else dst

            if new_src != src or new_dst != dst:
                edges_to_remove.append(edge_key)

                # Don't create self-loops
                if new_src != new_dst:
                    new_edge_key = (new_src, new_dst, rel_type)
                    edges_to_update.append((new_edge_key, edge))

        # Remove old edges
        for edge_key in edges_to_remove:
            del self.edges[edge_key]

        # Add updated edges
        for new_edge_key, old_edge in edges_to_update:
            if new_edge_key not in self.edges:
                self.edges[new_edge_key] = old_edge
                old_edge.src = new_edge_key[0]
                old_edge.dst = new_edge_key[1]
            else:
                # Merge edge weights
                existing_edge = self.edges[new_edge_key]
                existing_edge.weight = min(1.0, existing_edge.weight + old_edge.weight)
                existing_edge.support_pos += old_edge.support_pos
                existing_edge.support_neg += old_edge.support_neg

    def _remove_concept(self, concept_id: str):
        """Remove concept and clean up references"""
        if concept_id in self.concepts:
            del self.concepts[concept_id]

        if self.graph.has_node(concept_id):
            self.graph.remove_node(concept_id)

        # Remove from embedding index
        if concept_id in self.concept_ids:
            idx = self.concept_ids.index(concept_id)
            self.concept_ids.pop(idx)
            self._update_embedding_index()

    def _update_embedding_index(self):
        """Update embedding index for similarity search"""
        if not self.concepts:
            self.embedding_index = None
            self.concept_ids = []
            return

        self.concept_ids = list(self.concepts.keys())
        embeddings = [self.concepts[cid].embedding for cid in self.concept_ids]
        self.embedding_index = np.vstack(embeddings)

        # Normalize embeddings for cosine similarity
        norms = np.linalg.norm(self.embedding_index, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        self.embedding_index = self.embedding_index / norms

    def _generate_prototype_id(self, text: str) -> str:
        """Generate consistent ID for prototype based on text"""
        return f"proto_{hash(text.lower().strip()) % 1000000}"

    def start_consolidation_background(self):
        """Start background consolidation process"""
        if self.consolidation_running:
            return

        self.consolidation_running = True
        self.consolidation_thread = threading.Thread(
            target=self._consolidation_loop, daemon=True
        )
        self.consolidation_thread.start()
        logger.info("Started background consolidation process")

    def stop_consolidation_background(self):
        """Stop background consolidation process"""
        self.consolidation_running = False
        if self.consolidation_thread:
            self.consolidation_thread.join(timeout=5.0)
        logger.info("Stopped background consolidation process")

    def _consolidation_loop(self):
        """Background consolidation loop"""
        last_merge_check = time.time()
        last_promotion_check = time.time()
        last_pruning = time.time()

        while self.consolidation_running:
            current_time = time.time()

            try:
                # Check for concept merging
                if (
                    current_time - last_merge_check
                    >= self.config["concept_merge_interval"]
                ):
                    self._check_concept_merging()
                    last_merge_check = current_time

                # Check prototype promotion
                if (
                    current_time - last_promotion_check
                    >= self.config["prototype_promotion_interval"]
                ):
                    self._check_prototype_promotion()
                    last_promotion_check = current_time

                # Prune stale edges
                if (
                    current_time - last_pruning
                    >= self.config["edge_staleness_threshold"]
                ):
                    self._prune_stale_edges()
                    last_pruning = current_time

                time.sleep(10.0)  # Check every 10 seconds

            except Exception as e:
                logger.error(f"Error in consolidation loop: {e}")
                time.sleep(30.0)  # Back off on error

    def _check_concept_merging(self):
        """Check for concepts that should be merged"""
        if len(self.concepts) < 2:
            return

        merge_candidates = []
        concept_ids = list(self.concepts.keys())

        # SAMple pairs to avoid O(n²) complexity
        max_pairs = min(1000, len(concept_ids) * 2)
        import random

        for _ in range(max_pairs):
            id1, id2 = random.SAMple(concept_ids, 2)
            concept1 = self.concepts[id1]
            concept2 = self.concepts[id2]

            similarity = concept1.get_similarity(concept2)
            if similarity >= self.merge_threshold:
                # Additional checks for merging
                context_overlap = len(
                    concept1.stats["contexts"] & concept2.stats["contexts"]
                )
                if context_overlap > 0:  # Only merge if they share contexts
                    merge_candidates.append((id1, id2, similarity))

        # Merge highest similarity pairs first
        merge_candidates.sort(key=lambda x: x[2], reverse=True)

        for id1, id2, similarity in merge_candidates[:3]:  # Limit merges per cycle
            if id1 in self.concepts and id2 in self.concepts:  # Check they still exist
                self.merge_concepts(id1, id2)

    def _check_prototype_promotion(self):
        """Check prototypes for promotion to concepts"""
        promotions = []

        for proto_id, prototype in list(self.prototypes.items()):
            if prototype.should_promote():
                promotions.append(proto_id)

        for proto_id in promotions:
            if proto_id in self.prototypes:  # Double-check existence
                self._promote_prototype(proto_id)

    def _prune_stale_edges(self):
        """Remove stale and unreliable edges"""
        current_time = time.time()
        stale_threshold = self.config["edge_staleness_threshold"]

        edges_to_remove = []

        for edge_key, edge in self.edges.items():
            if (
                edge.is_stale(stale_threshold) and edge.reliability < 0.3
            ) or edge.weight < 0.01:
                edges_to_remove.append(edge_key)

        for edge_key in edges_to_remove:
            del self.edges[edge_key]
            self.performance_metrics.edges_pruned += 1

        if edges_to_remove:
            logger.info(f"Pruned {len(edges_to_remove)} stale edges")

    def save_to_disk(self, filepath: str):
        """Save concept graph to disk"""
        with self.lock:
            graph_data = {
                "concepts": {
                    cid: asdict(concept) for cid, concept in self.concepts.items()
                },
                "edges": {
                    f"{k[0]}_{k[1]}_{k[2]}": asdict(edge)
                    for k, edge in self.edges.items()
                },
                "config": self.config,
                "performance_metrics": asdict(self.performance_metrics),
            }

            with open(filepath, "wb") as f:
                pickle.dump(graph_data, f)

            logger.info(f"Saved concept graph to {filepath}")

    def load_from_disk(self, filepath: str):
        """Load concept graph from disk"""
        try:
            with open(filepath, "rb") as f:
                graph_data = pickle.load(f)

            with self.lock:
                # Restore concepts
                self.concepts = {}
                for cid, concept_dict in graph_data["concepts"].items():
                    concept_dict["embedding"] = np.array(concept_dict["embedding"])
                    concept_dict["stats"]["contexts"] = set(
                        concept_dict["stats"]["contexts"]
                    )
                    self.concepts[cid] = Concept(**concept_dict)

                # Restore edges
                self.edges = {}
                for edge_key_str, edge_dict in graph_data["edges"].items():
                    parts = edge_key_str.rsplit("_", 2)
                    edge_key = (parts[0], parts[1], parts[2])
                    self.edges[edge_key] = Edge(**edge_dict)

                # Restore configuration
                self.config.update(graph_data.get("config", {}))

                # Update indices
                self._update_embedding_index()

                # Rebuild graph structure
                self.graph.clear()
                for concept_id in self.concepts:
                    self.graph.add_node(concept_id)

                for (src, dst, rel_type), edge in self.edges.items():
                    self.graph.add_edge(src, dst, type=rel_type, weight=edge.weight)

            logger.info(f"Loaded concept graph from {filepath}")

        except Exception as e:
            logger.error(f"Failed to load concept graph: {e}")

    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get comprehensive graph statistics"""
        with self.lock:
            stats = {
                "num_concepts": len(self.concepts),
                "num_edges": len(self.edges),
                "num_prototypes": len(self.prototypes),
                "average_degree": 0.0,
                "top_concepts": [],
                "concept_types": Counter(),
                "edge_types": Counter(),
            }

            if self.concepts:
                # Calculate average degree
                degrees = [self.graph.degree(node) for node in self.graph.nodes()]
                stats["average_degree"] = sum(degrees) / len(degrees) if degrees else 0

                # Top concepts by usage
                concept_usage = [
                    (cid, c.stats["usage_count"]) for cid, c in self.concepts.items()
                ]
                concept_usage.sort(key=lambda x: x[1], reverse=True)
                stats["top_concepts"] = concept_usage[:10]

                # Edge type distribution
                for edge in self.edges.values():
                    stats["edge_types"][edge.type] += 1

            return stats


# Test and demonstration
if __name__ == "__main__":
    print("SAM CONCEPT GRAPH SYSTEM ACTIVATED!")

    # Initialize concept graph
    graph = ConceptGraph(embedding_dim=128)

    # Start background consolidation
    graph.start_consolidation_background()

    try:
        # Test concept creation
        print("\nTESTING CONCEPT CREATION:")

        # Create test concepts
        concept1_emb = np.random.rand(128)
        concept2_emb = np.random.rand(128)
        concept3_emb = concept1_emb + np.random.rand(128) * 0.1  # Similar to concept1

        graph.add_concept(
            "ai_concept", concept1_emb, "artificial intelligence", "tech_context"
        )
        graph.add_concept(
            "ml_concept", concept2_emb, "machine learning", "tech_context"
        )
        graph.add_concept("ai_variant", concept3_emb, "AI technology", "tech_context")

        # Add relationships
        graph.add_relationship("ai_concept", "ml_concept", "includes", 0.8)
        graph.add_relationship("ml_concept", "ai_concept", "part_of", 0.9)

        # Test similarity search
        print("\nTESTING SIMILARITY SEARCH:")
        similar = graph.find_similar_concepts(concept1_emb, k=3)
        for concept_id, similarity in similar:
            print(f"  Similar: {concept_id} (similarity: {similarity:.3f})")

        # Test prototype system
        print("\nTESTING PROTOTYPE SYSTEM:")
        for i in range(5):  # Add multiple occurrences
            graph.add_prototype(
                "deep learning",
                np.random.rand(128),
                f"context_{i}",
                ["ai_concept", "ml_concept"],
            )

        # Let consolidation run for a bit
        time.sleep(2.0)

        # Print statistics
        print("\nGRAPH STATISTICS:")
        stats = graph.get_graph_statistics()
        for key, value in stats.items():
            if key != "top_concepts":
                print(f"  {key}: {value}")

        print(f"\nTop concepts by usage:")
        for concept_id, usage in stats["top_concepts"][:5]:
            print(f"  {concept_id}: {usage} uses")

        # Test graph persistence
        print("\nTESTING PERSISTENCE:")
        graph.save_to_disk("/tmp/test_concept_graph.pkl")

        # Create new graph and load
        new_graph = ConceptGraph()
        new_graph.load_from_disk("/tmp/test_concept_graph.pkl")
        print(f"  Loaded graph with {len(new_graph.concepts)} concepts")

    finally:
        graph.stop_consolidation_background()

    print("\n🚀 Concept Graph system ready for knowledge evolution!")
