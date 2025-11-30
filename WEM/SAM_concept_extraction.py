"""
SAM Rich Concept Extraction - Extract Semantic Concepts from Events
Goes beyond single words to extract multi-word phrases, noun phrases, and semantic units.

NO SHORTCUTS. Extract the actual semantic concepts!

Built by SAAAM LLC - ALL OR NOTHING! 🔥
"""

import re
import spacy
import numpy as np
from typing import List, Dict, Tuple, Set
from collections import Counter
import logging

logger = logging.getLogger(__name__)


class ConceptExtractor:
    """
    Extracts rich semantic concepts from text events.
    Goes beyond tokenization to extract meaningful semantic units.
    """

    def __init__(self):
        # Load spaCy for NLP
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("Loading spaCy model...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")

        # Important POS tags for concept extraction
        self.concept_pos_tags = {
            "NOUN", "PROPN", "VERB", "ADJ", "NUM"
        }

        # Multi-word concept patterns
        self.multiword_patterns = [
            # Noun phrases (most common conceptual units)
            [{"POS": "ADJ", "OP": "*"}, {"POS": "NOUN", "OP": "+"}],
            [{"POS": "NOUN", "OP": "+"}, {"POS": "NOUN", "OP": "+"}],

            # Proper nouns
            [{"POS": "PROPN", "OP": "+"}],

            # Verb phrases
            [{"POS": "VERB"}, {"POS": "NOUN"}],
            [{"POS": "VERB"}, {"POS": "ADV"}],

            # Technical terms
            [{"POS": "ADJ"}, {"POS": "NOUN"}, {"POS": "NOUN"}],
        ]

        logger.info("ConceptExtractor initialized with rich semantic extraction! 🧠")

    def extract_concepts_from_text(
        self, text: str, min_concept_length: int = 2
    ) -> List[Dict[str, any]]:
        """
        Extract rich semantic concepts from text.
        Returns list of concept dictionaries with text and metadata.
        """
        concepts = []
        doc = self.nlp(text)

        # 1. Extract noun phrases (primary concepts)
        for chunk in doc.noun_chunks:
            concept_text = chunk.text.strip()
            if len(concept_text) >= min_concept_length:
                concepts.append({
                    "text": concept_text,
                    "type": "noun_phrase",
                    "head": chunk.root.text,
                    "importance": self._calculate_importance(chunk),
                    "start": chunk.start_char,
                    "end": chunk.end_char,
                })

        # 2. Extract named entities (important concepts)
        for ent in doc.ents:
            concepts.append({
                "text": ent.text,
                "type": f"entity_{ent.label_.lower()}",
                "head": ent.text,
                "importance": 0.9,  # Entities are important
                "start": ent.start_char,
                "end": ent.end_char,
            })

        # 3. Extract key single words (fallback)
        for token in doc:
            if (token.pos_ in self.concept_pos_tags and
                not token.is_stop and
                len(token.text) >= min_concept_length):

                # Check if not already part of a multi-word concept
                already_in_concept = any(
                    c["start"] <= token.idx < c["end"]
                    for c in concepts
                )

                if not already_in_concept:
                    concepts.append({
                        "text": token.text,
                        "type": f"word_{token.pos_.lower()}",
                        "head": token.text,
                        "importance": 0.5,
                        "start": token.idx,
                        "end": token.idx + len(token.text),
                    })

        # 4. Deduplicate and rank by importance
        concepts = self._deduplicate_concepts(concepts)
        concepts.sort(key=lambda c: c["importance"], reverse=True)

        logger.debug(f"Extracted {len(concepts)} concepts from: '{text[:50]}...'")

        return concepts

    def _calculate_importance(self, chunk) -> float:
        """Calculate importance score for a concept"""
        score = 0.6  # Base score

        # Longer phrases often more specific/important
        if len(chunk) >= 3:
            score += 0.2

        # Contains proper nouns
        if any(token.pos_ == "PROPN" for token in chunk):
            score += 0.2

        # Root is important POS
        if chunk.root.pos_ in {"NOUN", "PROPN"}:
            score += 0.1

        # Dependency is subject/object (semantically central)
        if chunk.root.dep_ in {"nsubj", "dobj", "pobj"}:
            score += 0.1

        return min(1.0, score)

    def _deduplicate_concepts(self, concepts: List[Dict]) -> List[Dict]:
        """
        Remove duplicate concepts, keeping the most important version.
        Also removes concepts that are substrings of longer concepts.
        """
        # Sort by length (longer first) then importance
        concepts.sort(key=lambda c: (len(c["text"]), c["importance"]), reverse=True)

        kept_concepts = []
        seen_texts = set()

        for concept in concepts:
            text_lower = concept["text"].lower()

            # Skip if we've seen this exact text
            if text_lower in seen_texts:
                continue

            # Skip if this is a substring of a longer concept we already kept
            is_substring = any(
                text_lower in kept_text and text_lower != kept_text
                for kept_text in seen_texts
            )

            if not is_substring:
                kept_concepts.append(concept)
                seen_texts.add(text_lower)

        return kept_concepts

    def extract_from_events(self, events: List) -> List[Dict[str, any]]:
        """
        Extract concepts from a list of events.
        Combines concepts from all events and deduplicates.
        """
        all_concepts = []

        for event in events:
            if event.text and len(event.text.strip()) > 2:
                event_concepts = self.extract_concepts_from_text(event.text)

                # Tag with event type for context
                for concept in event_concepts:
                    concept["source_event_type"] = event.type
                    concept["source_event_id"] = event.id

                all_concepts.extend(event_concepts)

        # Global deduplication across all events
        all_concepts = self._deduplicate_concepts(all_concepts)

        return all_concepts


if __name__ == "__main__":
    print("🔥 SAM CONCEPT EXTRACTION - Testing Rich Semantic Extraction! 🔥\n")

    extractor = ConceptExtractor()

    test_texts = [
        "Machine learning is a subset of artificial intelligence.",
        "Neural networks are inspired by biological brains.",
        "Deep learning uses multiple layers of neurons.",
    ]

    for text in test_texts:
        print(f"Text: '{text}'")
        concepts = extractor.extract_concepts_from_text(text)
        print(f"Extracted {len(concepts)} concepts:")
        for i, concept in enumerate(concepts, 1):
            print(f"  {i}. '{concept['text']}' (type: {concept['type']}, importance: {concept['importance']:.2f})")
        print()

    print("✅ Rich concept extraction working! ALL OR NOTHING! 🚀")
