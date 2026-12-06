from typing import Dict, Any, List

class SemanticMemory:
    def __init__(self):
        self.knowledge = {}
        
    def learn_pattern(self, domain: str, pattern: Any):
        if domain not in self.knowledge:
            self.knowledge[domain] = []
        self.knowledge[domain].append(pattern)
        
    def get_domain_knowledge(self, domain: str) -> List[Any]:
        return self.knowledge.get(domain, [])
        
    def recommend_approach(self, problem_type: str) -> str:
        if problem_type in self.knowledge and self.knowledge[problem_type]:
            return f"Use pattern: {self.knowledge[problem_type][-1]}"
        return "Default approach"
