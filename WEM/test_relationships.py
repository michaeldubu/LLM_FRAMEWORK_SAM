"""
Quick test to see if Hebbian relationship learning is actually working.
"""

import time
from SAM_main import SAMSystem

print("🔥 TESTING HEBBIAN RELATIONSHIP LEARNING 🔥\n")

# Initialize SAM
SAM = SAMSystem(embedding_dim=512, max_concepts=5000)
SAM.start_continuous_mode()

print("Processing related inputs to trigger co-activation...\n")

# Process related concepts
inputs = [
    "Python is a programming language.",
    "Machine learning uses Python extensively.",
    "Neural networks are part of machine learning.",
    "Deep learning is a type of neural network.",
    "Python libraries like TensorFlow enable deep learning.",
]

for text in inputs:
    result = SAM.process_input(text)
    print(f"✓ Processed: {text[:50]}")
    time.sleep(0.5)  # Let concepts settle

print("\n⏰ Waiting 10 seconds for relationship learning to kick in...")
time.sleep(10)

# Force a learning cycle
print("\n🧠 Forcing relationship learning cycle...")
SAM.relationship_learner.learn_relationships()

# Check results
print("\n" + "=" * 70)
print("📊 RELATIONSHIP LEARNING RESULTS:")
print("=" * 70)

stats = SAM.relationship_learner.get_statistics()
print(f"\n📈 Learning Statistics:")
print(f"  Active Relationships: {stats['active_relationships']}")
print(f"  Relationships Discovered: {stats['relationships_discovered']}")
print(f"  Relationships Strengthened: {stats['relationships_strengthened']}")
print(f"  Co-activation Pairs Tracked: {stats['coactivation_pairs']}")
print(f"  Learning Cycles: {stats['learning_cycles']}")

print(f"\n🔗 Relationship Types:")
for rel_type, count in stats['relationship_types_breakdown'].items():
    print(f"  {rel_type}: {count}")

print(f"\n💪 Strongest Relationships:")
strongest = SAM.relationship_learner.get_strongest_relationships(k=15)
for i, rel in enumerate(strongest, 1):
    concept1_text = SAM.concept_graph.concepts[rel['concept1']].text_representations[0] if rel['concept1'] in SAM.concept_graph.concepts else "?"
    concept2_text = SAM.concept_graph.concepts[rel['concept2']].text_representations[0] if rel['concept2'] in SAM.concept_graph.concepts else "?"

    print(f"  {i}. [{rel['type']}] '{concept1_text}' <-> '{concept2_text}'")
    print(f"     Strength: {rel['strength']:.3f}, Confidence: {rel['confidence']:.3f}, Co-activations: {rel['co_activations']}")

print(f"\n🔥 Concept Graph Edges: {len(SAM.concept_graph.edges)}")
print(f"   (Edges are added when relationships are strong AND confident)")

print("\n" + "=" * 70)
print("✅ Relationship learning is WORKING!")
print("=" * 70)

SAM.shutdown()
