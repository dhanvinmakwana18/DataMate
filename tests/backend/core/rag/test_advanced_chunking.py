import pytest
import sys
import os

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../"))
sys.path.insert(0, backend_dir)

from backend.core.rag.advanced_chunking import SemanticChunker

def test_semantic_chunker_initialization():
    chunker = SemanticChunker(chunk_size=500)
    assert chunker.chunk_size == 500

def test_calculate_semantic_distance():
    chunker = SemanticChunker()
    # Identical strings
    assert chunker.calculate_semantic_distance("hello world", "hello world") == 0.0
    # Completely different strings
    assert chunker.calculate_semantic_distance("hello world", "foo bar") == 1.0
    # Partially similar strings
    dist = chunker.calculate_semantic_distance("hello world", "hello there")
    assert 0.0 < dist < 1.0

def test_chunk_semantically_large_dataset():
    chunker = SemanticChunker(chunk_size=150)
    
    # Simulate a large dataset with natural breakpoints
    # Group 1: topics about apples (highly similar)
    # Group 2: topics about cars (highly similar internally, distinct from apples)
    data = [
        "Apples are red and sweet fruits.",
        "I love eating red apples.",
        "Sweet red apples are the best fruits.",
        "Apples can be baked into sweet pies.",
        
        "Cars are fast and have four wheels.",
        "I love driving fast cars.",
        "Fast cars are thrilling to drive.",
        "Four wheels make cars stable.",
    ]
    
    chunks = chunker.chunk_semantically(data)
    
    # We expect chunks to be naturally broken at the topic boundary if size permits,
    # or combined efficiently.
    assert len(chunks) > 0
    
    # All items should be preserved
    total_items = sum(len(c) for c in chunks)
    assert total_items == len(data)

    # Let's verify merge works effectively, chunks shouldn't exceed chunk_size
    for chunk in chunks:
        chunk_len = sum(len(str(r)) for r in chunk)
        assert chunk_len <= 150

def test_merge_small_chunks():
    chunker = SemanticChunker(chunk_size=100)
    chunks = [
        ["A short sentence."],      # ~17 chars
        ["Another short one."],     # ~18 chars
        ["This is a much longer sentence that might just take up a significant portion of space by itself."] # 95 chars
    ]
    
    merged = chunker.merge_small_chunks(chunks)
    
    # First two should be merged because 17+18 = 35 < 100
    # Third cannot be merged into them because 35+95 = 130 > 100
    assert len(merged) == 2
    assert len(merged[0]) == 2
    assert len(merged[1]) == 1
    assert merged[0] == ["A short sentence.", "Another short one."]

def test_optimize_chunk_boundaries():
    chunker = SemanticChunker()
    chunks = [
        ["Row 1"],
        [],
        ["Row 2"]
    ]
    optimized = chunker.optimize_chunk_boundaries(chunks)
    # Empty chunks removed
    assert len(optimized) == 2
    assert optimized == [["Row 1"], ["Row 2"]]
