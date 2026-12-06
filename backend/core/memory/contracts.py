from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, AsyncGenerator
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime
import uuid

class MemoryType(str, Enum):
    EPISODIC = "episodic"           # Conversation history
    SEMANTIC = "semantic"           # Knowledge base / facts
    PROCEDURAL = "procedural"       # Skills / procedures
    WORKING = "working"             # Current session context

class MemoryScope(str, Enum):
    GLOBAL = "global"               # Shared across all projects
    PROJECT = "project"             # Project-specific
    SESSION = "session"             # Current conversation only
    USER = "user"                   # User-specific

class MemoryEntry(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    memory_type: MemoryType
    scope: MemoryScope
    project_id: Optional[str] = None
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    metadata: Dict = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    access_count: int = 0
    importance: float = 1.0  # 0-1, for retention policies
    tags: List[str] = Field(default_factory=list)
    source: str = "user"  # user, assistant, system, tool

class ConversationTurn(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    project_id: Optional[str] = None
    user_id: Optional[str] = None
    role: str  # user, assistant, system, tool
    content: str
    metadata: Dict = Field(default_factory=dict)
    tokens: Optional[int] = None
    model: Optional[str] = None
    latency_ms: Optional[int] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    parent_turn_id: Optional[str] = None  # For branching conversations

class ProjectContext(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    project_id: str
    name: str
    description: str
    metadata: Dict = Field(default_factory=dict)
    # Structured project knowledge
    goals: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    key_decisions: List[Dict] = Field(default_factory=list)
    architecture_notes: List[str] = Field(default_factory=list)
    code_patterns: List[Dict] = Field(default_factory=list)
    domain_knowledge: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    version: int = 1

class SearchQuery(BaseModel):
    query: str
    memory_types: List[MemoryType] = Field(default_factory=lambda: [MemoryType.SEMANTIC, MemoryType.EPISODIC])
    scopes: List[MemoryScope] = Field(default_factory=lambda: [MemoryScope.PROJECT, MemoryScope.GLOBAL])
    project_id: Optional[str] = None
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    limit: int = 10
    score_threshold: float = 0.5
    filters: Dict = Field(default_factory=dict)
    include_metadata: bool = True

class SearchResult(BaseModel):
    entry: MemoryEntry
    score: float
    matched_content: Optional[str] = None  # Highlighted snippet

class NemotronRequest(BaseModel):
    messages: List[Dict]  # OpenAI format: role, content
    model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    temperature: float = 0.7
    max_tokens: int = 4096
    top_p: float = 0.95
    stream: bool = False
    stop: Optional[List[str]] = None
    # Custom extensions
    project_id: Optional[str] = None
    session_id: Optional[str] = None
    inject_memory: bool = True
    memory_limit: int = 5
    system_prompt: Optional[str] = None

class NemotronResponse(BaseModel):
    id: str
    choices: List[Dict]
    usage: Dict
    model: str
    created: int
    # Custom extensions
    memory_injected: List[str] = Field(default_factory=list)  # Memory IDs used
    latency_ms: int = 0

class NemotronStreamChunk(BaseModel):
    id: str
    choices: List[Dict]
    model: str
    created: int

# Abstract interfaces for storage backends
class BaseMemoryStore(ABC):
    @abstractmethod
    async def add(self, entry: MemoryEntry) -> str:
        pass

    @abstractmethod
    async def get(self, entry_id: str) -> Optional[MemoryEntry]:
        pass

    @abstractmethod
    async def update(self, entry: MemoryEntry) -> bool:
        pass

    @abstractmethod
    async def delete(self, entry_id: str) -> bool:
        pass

    @abstractmethod
    async def search(self, query: SearchQuery) -> List[SearchResult]:
        pass

    @abstractmethod
    async def list_by_scope(self, scope: MemoryScope, project_id: Optional[str] = None,
                           session_id: Optional[str] = None, limit: int = 100) -> List[MemoryEntry]:
        pass

class BaseConversationStore(ABC):
    @abstractmethod
    async def add_turn(self, turn: ConversationTurn) -> str:
        pass

    @abstractmethod
    async def get_session(self, session_id: str, limit: int = 100,
                         before: Optional[str] = None) -> List[ConversationTurn]:
        pass

    @abstractmethod
    async def get_turn(self, turn_id: str) -> Optional[ConversationTurn]:
        pass

    @abstractmethod
    async def search_conversations(self, query: str, project_id: Optional[str] = None,
                                  session_id: Optional[str] = None, limit: int = 10) -> List[ConversationTurn]:
        pass
