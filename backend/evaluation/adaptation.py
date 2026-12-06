import json
import logging
from pathlib import Path
from typing import Dict, Any

# =====================================================================
# STAGE 4: ADAPTATION & DEPLOYMENT (The "System Updater")
# =====================================================================

class SystemAdapter:
    """
    Applies the curated knowledge back into the live system.
    Updates agent system prompts, hyperparameter defaults, or ML pipelines.
    """
    
    def __init__(self):
        self.logger = logging.getLogger("SystemAdapter")
        self.patterns_db = Path("datamate/learned_patterns.json")
        self.agent_config_path = Path("configs/agent_overrides.json")
        
        if not self.agent_config_path.exists():
            self.agent_config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.agent_config_path, "w") as f:
                json.dump({}, f)

    def update_agent_sops(self) -> Dict[str, Any]:
        """
        Reads curated patterns and generates 'System Prompt Overrides'
        (Standard Operating Procedures) for the agents.
        """
        if not self.patterns_db.exists():
            return {"status": "no_patterns"}
            
        with open(self.patterns_db, "r") as f:
            data = json.load(f)
            patterns = data.get("patterns", [])
            
        if not patterns:
            return {"status": "no_patterns"}
            
        # Group patterns by domain/agent
        sops = {}
        for p in patterns:
            domain = p.get("domain", "general")
            if domain not in sops:
                sops[domain] = []
            sops[domain].append(p.get("rule"))
            
        # Deploy these SOPs to the live config
        with open(self.agent_config_path, "w") as f:
            json.dump(sops, f, indent=4)
            
        self.logger.info(f"Deployed new SOPs to {len(sops)} domains.")
        return {"status": "success", "sops_deployed": len(sops)}

    def inject_context_to_agent(self, domain: str) -> str:
        """
        Called by agents at runtime (Pre-Flight) to load their learned instructions.
        """
        if not self.agent_config_path.exists():
            return ""
            
        with open(self.agent_config_path, "r") as f:
            sops = json.load(f)
            
        domain_rules = sops.get(domain, [])
        general_rules = sops.get("general", [])
        
        combined_rules = general_rules + domain_rules
        if not combined_rules:
            return ""
            
        context = "### LEARNED OPERATING PROCEDURES (From Continuous Learning) ###\n"
        for i, rule in enumerate(combined_rules, 1):
            context += f"{i}. {rule}\n"
            
        return context

class ModelDeployer:
    """Handles the promotion of new best ML parameters if drift is resolved."""
    
    def promote_parameters(self, model_name: str, best_params: dict):
        """Updates the default hyperparameters in the ModelEvaluator."""
        self.logger.info(f"Promoting {best_params} as new defaults for {model_name}.")
        # In a real system, this would write to a model registry or MLflow
        pass
