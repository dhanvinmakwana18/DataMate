from dataclasses import dataclass, field
from typing import Set, Dict, Any, Optional
from datetime import datetime

@dataclass
class Superstep:
    """Represents one execution boundary.
    
    All nodes in a superstep are independent.
    After all superstep nodes complete, state is stable.
    Only checkpoint after superstep completion.
    """
    
    step_number: int
    ready_nodes: Set[str] = field(default_factory=set)
    completed_nodes: Set[str] = field(default_factory=set)
    failed_nodes: Set[str] = field(default_factory=set)
    state_snapshot: Dict[str, Any] = field(default_factory=dict)
    started_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    
    @property
    def is_complete(self) -> bool:
        """All ready nodes have finished (completed or failed)"""
        return len(self.ready_nodes) == (len(self.completed_nodes) + len(self.failed_nodes))
    
    @property
    def all_nodes(self) -> Set[str]:
        """All nodes that ran in this superstep"""
        return self.completed_nodes | self.failed_nodes
    
    def duration_ms(self) -> int:
        """Time taken for superstep"""
        if self.completed_at is None:
            return 0
        return int((self.completed_at - self.started_at).total_seconds() * 1000)
