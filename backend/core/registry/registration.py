from abc import ABC, abstractmethod

class ComponentRegistrar(ABC):
    """Base class for registering components into the ComponentRegistry."""
    
    @abstractmethod
    def register(self, registry) -> None:
        """Called explicitly by the container, NOT at import time."""
        pass
