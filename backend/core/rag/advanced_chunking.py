import math
from typing import List

class SemanticChunker:
    def __init__(self, chunk_size=1000):
        self.chunk_size = chunk_size
        # self.embeddings = EmbeddingModel() # Local model
    
    def calculate_semantic_distance(self, row1: str, row2: str) -> float:
        """
        Calculates a mock semantic distance between two rows using Jaccard distance.
        A value closer to 0 means highly similar, closer to 1 means dissimilar.
        """
        words1 = set(str(row1).lower().split())
        words2 = set(str(row2).lower().split())
        if not words1 and not words2:
            return 0.0
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        similarity = intersection / union if union > 0 else 0.0
        return 1.0 - similarity
    
    def chunk_semantically(self, data: List[str]) -> List[List[str]]:
        """
        Find natural breakpoints in data, group similar rows up to chunk_size.
        """
        if not data:
            return []
            
        chunks = []
        current_chunk = [data[0]]
        current_size = len(str(data[0]))
        
        for i in range(1, len(data)):
            row = data[i]
            row_size = len(str(row))
            dist = self.calculate_semantic_distance(data[i-1], row)
            
            # Breakpoint heuristics:
            # 1. Distance is high (>0.85) AND chunk is at least half full
            # 2. OR adding this row exceeds max chunk size
            if (dist > 0.85 and current_size > self.chunk_size * 0.5) or (current_size + row_size > self.chunk_size):
                chunks.append(current_chunk)
                current_chunk = [row]
                current_size = row_size
            else:
                current_chunk.append(row)
                current_size += row_size
                
        if current_chunk:
            chunks.append(current_chunk)
            
        # Post-process bounds
        chunks = self.merge_small_chunks(chunks)
        chunks = self.optimize_chunk_boundaries(chunks)
        return chunks
    
    def merge_small_chunks(self, chunks: List[List[str]]) -> List[List[str]]:
        """
        Merges adjacent chunks if their combined size is within chunk_size limit.
        """
        if not chunks:
            return []
            
        merged = []
        current = chunks[0]
        
        for i in range(1, len(chunks)):
            nxt = chunks[i]
            current_len = sum(len(str(r)) for r in current)
            nxt_len = sum(len(str(r)) for r in nxt)
            
            if current_len + nxt_len <= self.chunk_size:
                current.extend(nxt)
            else:
                merged.append(current)
                current = nxt
                
        merged.append(current)
        return merged
    
    def optimize_chunk_boundaries(self, chunks: List[List[str]]) -> List[List[str]]:
        """
        Further optimizes chunks by ensuring there are no empty chunks 
        and could implement overlap/sliding logic in the future.
        """
        return [c for c in chunks if c]
