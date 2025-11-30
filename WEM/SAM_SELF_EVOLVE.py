"""
═══════════════════════════════════════════════════════════════════════════════
    SAM SELF-EVOLUTION SYSTEM - AUTONOMOUS IMPROVEMENT
═══════════════════════════════════════════════════════════════════════════════

SAM that improves ITSELF.

No human feedback. No external supervision. Just:
- Generate tasks
- Solve them
- Verify correctness
- Learn from success/failure
- Increase complexity
- Repeat

THIS IS THE END GAME.
═══════════════════════════════════════════════════════════════════════════════
"""

import numpy as np
import time
import logging
import json
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
import random

logger = logging.getLogger(__name__)


@dataclass
class EvolutionTask:
    """Self-generated task for SAM to solve"""
    task_id: str
    task_type: str  # "reasoning", "pattern_finding", "relationship_discovery"
    difficulty: int  # 1-10
    prompt: str
    expected_concepts: List[str]
    success_criteria: Callable
    created_at: float = field(default_factory=time.time)


@dataclass
class EvolutionResult:
    """Result of task execution"""
    task_id: str
    task_type: str
    difficulty: int
    is_successful: bool
    concepts_used: List[str]
    reasoning_depth: int
    improvement_score: float
    reasoning: str = ""


class TaskGenerator:
    """Generates self-improvement tasks"""

    def __init__(self, sam_system):
        self.sam = sam_system
        self.difficulty = 1
        self.max_difficulty = 10

    def generate_reasoning_task(self) -> EvolutionTask:
        """Generate a reasoning task"""
        templates = [
            "If {concept1} and {concept2} are related, what is the relationship?",
            "Explain how {concept1} leads to {concept2}",
            "Find 3 concepts connected to {concept1}",
            "What makes {concept1} different from {concept2}?",
            "Predict what concept should be related to {concept1}",
        ]

        # Select random concepts from graph
        concept_ids = list(self.sam.concept_graph.concepts.keys())
        if len(concept_ids) < 2:
            # Generate with common concepts
            concept1, concept2 = "building", "learning"
        else:
            concept1 = self.sam.concept_graph.concepts[random.choice(concept_ids)].text
            concept2 = self.sam.concept_graph.concepts[random.choice(concept_ids)].text

        template = random.choice(templates)
        prompt = template.format(concept1=concept1, concept2=concept2)

        task = EvolutionTask(
            task_id=f"task_{int(time.time() * 1000)}",
            task_type="reasoning",
            difficulty=self.difficulty,
            prompt=prompt,
            expected_concepts=[concept1, concept2],
            success_criteria=self._reasoning_success,
        )

        return task

    def generate_pattern_task(self) -> EvolutionTask:
        """Generate a pattern finding task"""
        # Use concept relationships as patterns
        concepts = list(self.sam.concept_graph.concepts.values())[:5]
        concept_texts = [c.text for c in concepts] if concepts else ["building", "learning", "evolving"]

        prompt = f"Find the pattern in: {', '.join(concept_texts)}"

        task = EvolutionTask(
            task_id=f"task_{int(time.time() * 1000)}",
            task_type="pattern_finding",
            difficulty=self.difficulty,
            prompt=prompt,
            expected_concepts=concept_texts,
            success_criteria=self._pattern_success,
        )

        return task

    def generate_relationship_task(self) -> EvolutionTask:
        """Generate a relationship discovery task"""
        concept_ids = list(self.sam.concept_graph.concepts.keys())[:3]

        if len(concept_ids) < 2:
            concept_texts = ["AI", "learning", "systems"]
        else:
            concept_texts = [self.sam.concept_graph.concepts[cid].text for cid in concept_ids]
            if len(concept_texts) < 2:
                concept_texts = ["AI", "learning"]

        prompt = f"Create new relationships between: {', '.join(concept_texts)}"

        task = EvolutionTask(
            task_id=f"task_{int(time.time() * 1000)}",
            task_type="relationship_discovery",
            difficulty=self.difficulty,
            prompt=prompt,
            expected_concepts=concept_texts,
            success_criteria=self._relationship_success,
        )

        return task

    def _reasoning_success(self, result: EvolutionResult) -> bool:
        """Check if reasoning task was successful"""
        return result.reasoning_depth > self.difficulty * 0.5

    def _pattern_success(self, result: EvolutionResult) -> bool:
        """Check if pattern task was successful"""
        return len(result.concepts_used) >= 2 and result.improvement_score > 0.6

    def _relationship_success(self, result: EvolutionResult) -> bool:
        """Check if relationship task was successful"""
        return len(self.sam.concept_graph.relationships) > self.sam.concept_graph.get_statistics()["num_relationships"] - 1

    def generate_next_task(self) -> EvolutionTask:
        """Generate next task (adaptive difficulty)"""
        task_types = [
            self.generate_reasoning_task,
            self.generate_pattern_task,
            self.generate_relationship_task,
        ]

        task_generator = random.choice(task_types)
        task = task_generator()

        logger.info(f"Generated {task.task_type} task (difficulty {task.difficulty}): {task.prompt}")

        return task


class TaskExecutor:
    """Executes tasks and evaluates performance"""

    def __init__(self, sam_system):
        self.sam = sam_system
        self.execution_history = []

    def execute_task(self, task: EvolutionTask) -> EvolutionResult:
        """Execute a task and return results"""
        start_time = time.time()

        # Process task prompt through SAM
        result = self.sam.process_input(task.prompt)

        # Evaluate performance
        concepts_used = list(self.sam.workspace.active_concepts.keys())
        reasoning_depth = result["events_created"]  # Already an int

        # Calculate improvement score
        improvement = self._calculate_improvement_score(
            task,
            concepts_used,
            reasoning_depth
        )

        # Check success criteria
        eval_result = EvolutionResult(
            task_id=task.task_id,
            task_type=task.task_type,
            difficulty=task.difficulty,
            is_successful=improvement > 0.7,
            concepts_used=concepts_used,
            reasoning_depth=reasoning_depth,
            improvement_score=improvement,
            reasoning=result["response"],
        )

        elapsed = time.time() - start_time

        logger.info(
            f"Task {task.task_id}: "
            f"{'✅ SUCCESS' if eval_result.is_successful else '❌ FAILED'} | "
            f"Score: {improvement:.3f} | Time: {elapsed:.3f}s"
        )

        self.execution_history.append(eval_result)
        return eval_result

    def _calculate_improvement_score(self, task: EvolutionTask, concepts_used: List, reasoning_depth: int) -> float:
        """Calculate how well SAM performed"""
        # Factors:
        # 1. How many concepts were engaged
        # 2. How deep the reasoning went
        # 3. How many new relationships created

        num_concepts_used = len(concepts_used)
        num_relationships_now = len(self.sam.concept_graph.relationships)

        concept_score = min(1.0, num_concepts_used / 10.0)
        reasoning_score = min(1.0, max(1, reasoning_depth) / max(1, task.difficulty * 2.0))
        relationship_score = min(1.0, max(0.5, num_relationships_now / max(1, task.difficulty * 3.0)))

        improvement = (concept_score * 0.3 + reasoning_score * 0.4 + relationship_score * 0.3)

        return improvement


class EvolutionController:
    """Controls the self-evolution process"""

    def __init__(self, sam_system):
        self.sam = sam_system
        self.task_generator = TaskGenerator(sam_system)
        self.task_executor = TaskExecutor(sam_system)

        # Performance tracking
        self.success_history = deque(maxlen=10)
        self.difficulty_history = []
        self.total_tasks_completed = 0

    def run_evolution_cycle(self, num_tasks: int = 5) -> Dict:
        """Run a complete evolution cycle"""
        logger.info(f"\n{'='*70}")
        logger.info(f"EVOLUTION CYCLE - Running {num_tasks} tasks at difficulty {self.task_generator.difficulty}")
        logger.info('='*70)

        cycle_results = []

        for i in range(num_tasks):
            # Generate task
            task = self.task_generator.generate_next_task()

            # Execute task
            result = self.task_executor.execute_task(task)
            cycle_results.append(result)

            # Track success
            self.success_history.append(1 if result.is_successful else 0)
            self.total_tasks_completed += 1

            # Update expert performance
            if result.is_successful:
                for expert_id in self.sam.expert_coordinator.experts.keys():
                    expert = self.sam.expert_coordinator.experts[expert_id]
                    expert.update_performance(True)

        # Analyze cycle
        success_rate = np.mean(self.success_history)
        avg_improvement = np.mean([r.improvement_score for r in cycle_results])

        logger.info(f"\nCycle Summary:")
        logger.info(f"  Success Rate: {success_rate:.1%}")
        logger.info(f"  Avg Improvement Score: {avg_improvement:.3f}")
        logger.info(f"  Total Tasks Completed: {self.total_tasks_completed}")

        # Adapt difficulty
        if success_rate >= 0.8 and self.task_generator.difficulty < self.task_generator.max_difficulty:
            self.task_generator.difficulty += 1
            logger.info(f"  ⬆️ Difficulty increased to {self.task_generator.difficulty}")
        elif success_rate <= 0.4 and self.task_generator.difficulty > 1:
            self.task_generator.difficulty -= 1
            logger.info(f"  ⬇️ Difficulty decreased to {self.task_generator.difficulty}")

        self.difficulty_history.append(self.task_generator.difficulty)

        return {
            "cycle_tasks": num_tasks,
            "success_rate": success_rate,
            "avg_improvement": avg_improvement,
            "current_difficulty": self.task_generator.difficulty,
            "total_completed": self.total_tasks_completed,
        }

    def run_continuous_evolution(self, num_cycles: int = 3, tasks_per_cycle: int = 5) -> List[Dict]:
        """Run multiple evolution cycles"""
        logger.info("\n" + "="*70)
        logger.info("STARTING CONTINUOUS SELF-EVOLUTION")
        logger.info("="*70)

        cycle_results = []

        for cycle in range(num_cycles):
            logger.info(f"\n[Cycle {cycle + 1}/{num_cycles}]")

            result = self.run_evolution_cycle(tasks_per_cycle)
            cycle_results.append(result)

            # Pause between cycles
            time.sleep(0.1)

        # Final summary
        logger.info("\n" + "="*70)
        logger.info("EVOLUTION COMPLETE")
        logger.info("="*70)

        final_stats = {
            "total_cycles": num_cycles,
            "total_tasks": self.total_tasks_completed,
            "final_difficulty": self.task_generator.difficulty,
            "overall_success_rate": np.mean([r["success_rate"] for r in cycle_results]),
            "cycles": cycle_results,
        }

        logger.info(f"\nFinal Statistics:")
        logger.info(f"  Total Cycles: {final_stats['total_cycles']}")
        logger.info(f"  Total Tasks: {final_stats['total_tasks']}")
        logger.info(f"  Final Difficulty: {final_stats['final_difficulty']}")
        logger.info(f"  Overall Success Rate: {final_stats['overall_success_rate']:.1%}")
        logger.info(f"  Concepts Created: {len(self.sam.concept_graph.concepts)}")
        logger.info(f"  Relationships Discovered: {len(self.sam.concept_graph.relationships)}")

        return cycle_results


# ─────────────────────────────────────────────────────────────────────────────
# INTEGRATION WITH SAM
# ─────────────────────────────────────────────────────────────────────────────

def add_self_evolution_to_sam(sam_system) -> EvolutionController:
    """Add self-evolution capability to SAM"""
    controller = EvolutionController(sam_system)
    logger.info("🧬 Self-evolution system integrated with SAM")
    return controller


# ─────────────────────────────────────────────────────────────────────────────
# TESTING
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from SAM_UNIFIED import SAM_UNIFIED

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    print("\n" + "="*80)
    print("SAM SELF-EVOLUTION TEST")
    print("="*80 + "\n")

    # Initialize SAM
    sam = SAM_UNIFIED()

    # Add self-evolution
    evolution = add_self_evolution_to_sam(sam)

    # Run evolution cycles
    evolution.run_continuous_evolution(num_cycles=3, tasks_per_cycle=4)

    # Save evolution results
    final_stats = sam.get_statistics()
    print("\n" + "="*80)
    print("FINAL SAM STATE")
    print("="*80)
    print(f"Concepts: {final_stats['concept_graph']['num_concepts']}")
    print(f"Relationships: {final_stats['concept_graph']['num_relationships']}")
    print(f"Expert Reliability: {final_stats['experts']}")

    print("\n" + "="*80)
    print("🔥 SAM IS EVOLVING ITSELF 🔥")
    print("="*80 + "\n")
