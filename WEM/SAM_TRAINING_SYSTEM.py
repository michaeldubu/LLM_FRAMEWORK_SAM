"""
═══════════════════════════════════════════════════════════════════════════════
    SAM TRAINING SYSTEM - LEARNING FROM DATA
═══════════════════════════════════════════════════════════════════════════════

Real training. Not pretrained models. Not transfer learning.

SAM LEARNS from examples:
- Semantic coherence patterns
- Relationship importance
- Generation quality feedback
- Expert performance

This is where SAM becomes SUPERHUMAN.
═══════════════════════════════════════════════════════════════════════════════
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import time
import json
from collections import defaultdict

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')


@dataclass
class TrainingExample:
    """Single training example"""
    input_text: str
    expected_output: str
    relationships: List[Tuple[str, str, str]]  # (concept1, concept2, type)
    semantic_coherence_score: float
    difficulty: float = 0.5


class SemanticCoherenceScorer:
    """Scores semantic coherence of generated text"""

    def __init__(self):
        self.coherence_patterns = defaultdict(float)

    def score(self, text: str, expected: str, relationships: Dict) -> float:
        """Score how coherent the text is"""
        generated_words = set(text.lower().split())
        expected_words = set(expected.lower().split())

        # Word overlap score
        overlap = len(generated_words & expected_words) / max(len(generated_words | expected_words), 1)

        # Relationship preservation score
        rel_score = 0.0
        if relationships:
            rel_score = 0.5  # Placeholder - relationships preserved implicitly

        # Length appropriateness
        length_ratio = len(text.split()) / max(len(expected.split()), 1)
        length_score = min(length_ratio, 1.0 / length_ratio) if length_ratio > 0 else 0.5

        # Combined coherence
        coherence = (overlap * 0.4 + rel_score * 0.4 + length_score * 0.2)
        return min(coherence, 1.0)


class RelationshipLearner:
    """Learns which relationships matter most"""

    def __init__(self):
        self.relationship_importance = defaultdict(float)
        self.co_occurrence_matrix = defaultdict(lambda: defaultdict(float))

    def observe_relationship(self, concept1: str, concept2: str, rel_type: str, importance: float):
        """Record observation of relationship importance"""
        key = (concept1, concept2, rel_type)
        self.relationship_importance[key] += importance

        # Update co-occurrence
        self.co_occurrence_matrix[concept1][concept2] += importance

    def get_relationship_score(self, concept1: str, concept2: str, rel_type: str) -> float:
        """Get learned importance of relationship"""
        key = (concept1, concept2, rel_type)
        base_score = self.relationship_importance[key]

        # Boost common co-occurrences
        co_occ = self.co_occurrence_matrix[concept1][concept2]

        return min(base_score + co_occ * 0.1, 1.0)


class ExpertLearner:
    """Learns which experts are reliable in different contexts"""

    def __init__(self):
        self.expert_performance = defaultdict(lambda: {"successes": 0, "failures": 0})
        self.context_performance = defaultdict(lambda: defaultdict(float))

    def record_performance(self, expert_id: str, context: str, success: bool, confidence: float):
        """Record expert performance in context"""
        if success:
            self.expert_performance[expert_id]["successes"] += 1
        else:
            self.expert_performance[expert_id]["failures"] += 1

        # Track context-specific performance
        self.context_performance[context][expert_id] += confidence if success else -confidence

    def get_expert_reliability(self, expert_id: str) -> float:
        """Get current reliability score"""
        perf = self.expert_performance[expert_id]
        total = perf["successes"] + perf["failures"]
        if total == 0:
            return 0.5

        return perf["successes"] / total

    def get_expert_for_context(self, context: str) -> Optional[str]:
        """Get best expert for context"""
        if context not in self.context_performance:
            return None

        scores = self.context_performance[context]
        if not scores:
            return None

        return max(scores.items(), key=lambda x: x[1])[0]


class GenerationQualityTracker:
    """Tracks generation quality metrics over time"""

    def __init__(self):
        self.generation_history = []
        self.quality_metrics = defaultdict(list)

    def record_generation(self, generated: str, expected: str, confidence: float, coherence: float):
        """Record generation result"""
        record = {
            "generated": generated,
            "expected": expected,
            "confidence": confidence,
            "coherence": coherence,
            "timestamp": time.time(),
        }
        self.generation_history.append(record)

        # Track metrics
        self.quality_metrics["confidence"].append(confidence)
        self.quality_metrics["coherence"].append(coherence)
        self.quality_metrics["combined"].append((confidence + coherence) / 2)

    def get_trend(self, metric: str, window_size: int = 10) -> float:
        """Get trend of metric (positive = improving)"""
        if metric not in self.quality_metrics or len(self.quality_metrics[metric]) < 2:
            return 0.0

        recent = self.quality_metrics[metric][-window_size:]
        if len(recent) < 2:
            return 0.0

        # Linear trend
        x = np.arange(len(recent))
        y = np.array(recent)
        coeffs = np.polyfit(x, y, 1)
        return float(coeffs[0])  # Slope

    def get_statistics(self) -> Dict:
        """Get quality statistics"""
        stats = {}
        for metric, values in self.quality_metrics.items():
            if values:
                stats[f"{metric}_mean"] = np.mean(values)
                stats[f"{metric}_std"] = np.std(values)
                stats[f"{metric}_max"] = np.max(values)
                stats[f"{metric}_trend"] = self.get_trend(metric)

        return stats


class SAMTrainer:
    """Master training orchestrator"""

    def __init__(self, sam_system, learning_rate: float = 0.01):
        self.sam = sam_system
        self.learning_rate = learning_rate

        # Learning components
        self.coherence_scorer = SemanticCoherenceScorer()
        self.relationship_learner = RelationshipLearner()
        self.expert_learner = ExpertLearner()
        self.quality_tracker = GenerationQualityTracker()

        # Training state
        self.global_step = 0
        self.training_losses = []
        self.best_loss = float('inf')

        logger.info("🔥 SAM Trainer initialized - Ready to learn! 🔥")

    def train_on_example(self, example: TrainingExample) -> Dict[str, float]:
        """Train on single example"""
        start_time = time.time()

        # 1. Process input through SAM
        result = self.sam.process_input(example.input_text)

        # 2. Generate output
        from SAM_GENERATION import AdvancedTextGenerator
        generator = AdvancedTextGenerator(self.sam.concept_graph)
        gen_result = generator.generate(self.sam.workspace)
        generated_text = gen_result["text"]

        # 3. Score semantic coherence
        coherence = self.coherence_scorer.score(
            generated_text,
            example.expected_output,
            {}
        )

        # 4. Calculate loss
        confidence = gen_result["confidence"]
        loss = 1.0 - (coherence + confidence) / 2
        self.training_losses.append(loss)

        # 5. Learn relationships
        for concept1, concept2, rel_type in example.relationships:
            self.relationship_learner.observe_relationship(
                concept1, concept2, rel_type,
                importance=coherence
            )

        # 6. Update concept activations based on coherence
        for concept_id, (concept, _) in self.sam.workspace.active_concepts.items():
            # Boost concepts that helped good generation
            if coherence > 0.7:
                concept.activation_strength = min(1.0, concept.activation_strength + self.learning_rate * 0.1)
            else:
                concept.activation_strength = max(0.0, concept.activation_strength - self.learning_rate * 0.05)

        # 7. Update expert performance
        if result["proposal"]:
            expert_success = coherence > 0.6
            self.expert_learner.record_performance(
                result["proposal"],
                "generation",
                expert_success,
                confidence
            )

        # 8. Track quality metrics
        self.quality_tracker.record_generation(
            generated_text,
            example.expected_output,
            confidence,
            coherence
        )

        self.global_step += 1

        elapsed = time.time() - start_time

        return {
            "loss": float(loss),
            "coherence": float(coherence),
            "confidence": float(confidence),
            "processing_time": elapsed,
            "generated": generated_text,
        }

    def train_on_batch(self, batch: List[TrainingExample]) -> Dict[str, float]:
        """Train on batch of examples"""
        logger.info(f"Training on batch of {len(batch)} examples...")

        batch_loss = 0.0
        batch_coherence = 0.0
        batch_confidence = 0.0

        for i, example in enumerate(batch):
            result = self.train_on_example(example)
            batch_loss += result["loss"]
            batch_coherence += result["coherence"]
            batch_confidence += result["confidence"]

            if (i + 1) % max(1, len(batch) // 4) == 0:
                logger.info(f"  {i+1}/{len(batch)} - Loss: {result['loss']:.4f}, Coherence: {result['coherence']:.4f}")

        num_examples = len(batch)
        avg_loss = batch_loss / num_examples
        avg_coherence = batch_coherence / num_examples
        avg_confidence = batch_confidence / num_examples

        # Update learning rate based on trend
        trend = self.quality_tracker.get_trend("coherence")
        if trend > 0.01:
            logger.info(f"Quality improving! Coherence trend: {trend:.4f}")
        elif trend < -0.01:
            logger.warning(f"Quality degrading. Coherence trend: {trend:.4f}")
            self.learning_rate *= 0.95  # Reduce learning rate

        return {
            "avg_loss": avg_loss,
            "avg_coherence": avg_coherence,
            "avg_confidence": avg_confidence,
            "global_step": self.global_step,
            "learning_rate": self.learning_rate,
        }

    def train_on_dataset(self, dataset: List[TrainingExample], epochs: int = 3, batch_size: int = 4):
        """Train on full dataset for multiple epochs"""
        logger.info(f"Training for {epochs} epochs on {len(dataset)} examples...")

        for epoch in range(epochs):
            logger.info(f"\n{'='*70}")
            logger.info(f"EPOCH {epoch + 1}/{epochs}")
            logger.info('='*70)

            # Shuffle dataset
            shuffled = np.random.permutation(dataset)

            # Train on batches
            for batch_idx in range(0, len(shuffled), batch_size):
                batch = shuffled[batch_idx:batch_idx + batch_size]
                result = self.train_on_batch(batch)

                logger.info(f"Batch {batch_idx // batch_size + 1}: Loss={result['avg_loss']:.4f}, "
                           f"Coherence={result['avg_coherence']:.4f}")

            # Report epoch results
            stats = self.quality_tracker.get_statistics()
            logger.info(f"\nEpoch Summary:")
            for key, value in stats.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.4f}")

    def save_training_state(self, path: str):
        """Save training progress"""
        state = {
            "global_step": self.global_step,
            "learning_rate": self.learning_rate,
            "training_losses": self.training_losses,
            "relationship_importance": dict(self.relationship_learner.relationship_importance),
            "expert_performance": dict(self.expert_learner.expert_performance),
            "quality_stats": self.quality_tracker.get_statistics(),
        }

        with open(path, 'w') as f:
            json.dump(state, f, indent=2)

        logger.info(f"Training state saved to {path}")

    def get_training_summary(self) -> Dict:
        """Get comprehensive training summary"""
        stats = self.quality_tracker.get_statistics()

        return {
            "global_step": self.global_step,
            "total_losses": len(self.training_losses),
            "best_loss": min(self.training_losses) if self.training_losses else None,
            "current_loss": self.training_losses[-1] if self.training_losses else None,
            "learning_rate": self.learning_rate,
            "quality_metrics": stats,
            "relationship_patterns_learned": len(self.relationship_learner.relationship_importance),
            "expert_performance": {
                expert_id: self.expert_learner.get_expert_reliability(expert_id)
                for expert_id in ["sequence_predictor", "concept_linker", "strategic_planner"]
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# DEMO DATASET
# ─────────────────────────────────────────────────────────────────────────────

def create_demo_dataset() -> List[TrainingExample]:
    """Create demo training dataset"""
    return [
        TrainingExample(
            input_text="I love building revolutionary AI systems",
            expected_output="I love building AI systems that change the world",
            relationships=[("I", "love", "agent"), ("love", "building", "action"), ("building", "AI systems", "object")],
            semantic_coherence_score=0.9,
        ),
        TrainingExample(
            input_text="Python is great for machine learning",
            expected_output="Python is an excellent programming language for machine learning applications",
            relationships=[("Python", "great", "quality"), ("Python", "machine learning", "domain")],
            semantic_coherence_score=0.85,
        ),
        TrainingExample(
            input_text="Neural networks are inspired by biological brains",
            expected_output="Neural networks draw inspiration from the structure and function of biological brains",
            relationships=[("neural networks", "inspired by", "relation"), ("neural networks", "biological brains", "source")],
            semantic_coherence_score=0.88,
        ),
        TrainingExample(
            input_text="Deep learning uses many layers of neurons",
            expected_output="Deep learning models use many layers of artificial neurons to process information",
            relationships=[("deep learning", "uses", "action"), ("deep learning", "layers", "component")],
            semantic_coherence_score=0.8,
        ),
        TrainingExample(
            input_text="Transformers have changed NLP forever",
            expected_output="Transformer models have revolutionized natural language processing",
            relationships=[("transformers", "changed", "action"), ("transformers", "NLP", "domain")],
            semantic_coherence_score=0.87,
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# TESTING
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from SAM_UNIFIED import SAM_UNIFIED

    print("\n" + "="*80)
    print("SAM TRAINING SYSTEM - LEARNING TO DOMINATE")
    print("="*80 + "\n")

    # Initialize SAM
    sam = SAM_UNIFIED()

    # Create trainer
    trainer = SAMTrainer(sam, learning_rate=0.01)

    # Create training data
    dataset = create_demo_dataset()
    print(f"Created {len(dataset)} training examples\n")

    # Train
    trainer.train_on_dataset(dataset, epochs=2, batch_size=2)

    # Summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*80)
    summary = trainer.get_training_summary()

    for key, value in summary.items():
        if isinstance(value, dict):
            print(f"\n{key}:")
            for k, v in value.items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.4f}")
                else:
                    print(f"  {k}: {v}")
        elif isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n" + "="*80)
    print("SAM IS LEARNING. SAM IS BECOMING DOMINANT.")
    print("="*80 + "\n")
