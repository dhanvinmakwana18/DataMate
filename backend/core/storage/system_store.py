from core.creation.spec import GeneratedAISystemSpec
import json

class AISystemStore:
    """Store serializable specs (not runtime instances)"""
    
    def __init__(self, db):
        self.db = db
    
    def save_system(self, spec: GeneratedAISystemSpec) -> str:
        """Save serializable spec to database"""
        
        # Fully serializable — no issues
        json_data = spec.to_json()
        
        self.db.execute(
            "INSERT INTO ai_systems (id, spec, created_at) VALUES (?, ?, ?)",
            (spec.id, json_data, spec.created_at)
        )
        
        return spec.id
    
    def load_system(self, system_id: str) -> GeneratedAISystemSpec:
        """Load spec from database"""
        
        row = self.db.execute(
            "SELECT spec FROM ai_systems WHERE id = ?",
            (system_id,)
        ).fetchone()
        
        if not row:
            raise ValueError(f"System {system_id} not found")
        
        # Deserialize with full validation
        spec = GeneratedAISystemSpec.from_json(row[0])
        return spec
    
    def load_and_instantiate(self, system_id: str, container) -> 'GeneratedAISystem':
        """Load spec and build runtime system"""
        
        spec = self.load_system(system_id)
        from core.creation.runtime import GeneratedAISystem
        return GeneratedAISystem(spec, container)
