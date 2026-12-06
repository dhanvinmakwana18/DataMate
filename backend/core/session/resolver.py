import json
from typing import Dict, Any, List
from backend.cli.utils.dependency import get_intelligence_core
from backend.intelligence.contracts import TaskComplexity

class ContextResolver:
    def __init__(self):
        self.core = get_intelligence_core()
        
    def resolve_intent(self, user_input: str, history: List[Dict], recent_analyses: List[Dict], active_schema: Dict) -> Dict[str, Any]:
        """
        Determines if the user's input is a follow-up to a previous analysis or a new query.
        Returns a structured dictionary indicating the resolved dataset target, filters to apply, and the clean goal.
        """
        system_prompt = (
            "You are the DataMate Context Resolver. The user is asking an analytical question in an interactive session.\n"
            "You must output ONLY valid JSON representing the resolved intent.\n\n"
            "Inputs provided to you:\n"
            "1. Conversation History (Recent messages)\n"
            "2. Recent Analyses (Metadata of previous analytical results)\n"
            "3. Active Dataset Schema\n\n"
            "Your task is to determine:\n"
            "- is_follow_up: boolean (True if referring to 'them', 'those', 'the previous group', 'that segment', etc. False if unrelated).\n"
            "- reference_result_id: string (If is_follow_up is True, which result_id from Recent Analyses are they referring to? Else null).\n"
            "- needs_clarification: boolean (True if the reference is ambiguous and you need the user to clarify, e.g. 'Which customers do you mean?').\n"
            "- clarification_message: string (The question to ask if needs_clarification is True).\n"
            "- resolved_goal: string (The self-contained analytical question. If follow up, incorporate the context. e.g. 'Which of the top 20 customers by revenue have overdue payments?').\n\n"
            "Output JSON format exactly:\n"
            "{\n"
            "  \"is_follow_up\": false,\n"
            "  \"reference_result_id\": null,\n"
            "  \"needs_clarification\": false,\n"
            "  \"clarification_message\": \"\",\n"
            "  \"resolved_goal\": \"What is the average satisfaction score?\"\n"
            "}"
        )
        
        prompt = (
            f"User Input: {user_input}\n\n"
            f"Conversation History: {json.dumps(history[-3:]) if history else 'None'}\n\n"
            f"Recent Analyses: {json.dumps(recent_analyses[:2]) if recent_analyses else 'None'}\n\n"
            f"Active Schema: {json.dumps(active_schema) if active_schema else 'None'}\n"
        )
        
        response = self.core.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            complexity=TaskComplexity.SIMPLE,
            temperature=0.0
        )
        
        try:
            content = getattr(response, 'content', str(response)).strip()
            # Strip markdown code blocks if any
            if content.startswith("```json"):
                content = content[7:-3].strip()
            elif content.startswith("```"):
                content = content[3:-3].strip()
            return json.loads(content)
        except Exception as e:
            # Fallback to safe defaults if parsing fails
            return {
                "is_follow_up": False,
                "reference_result_id": None,
                "needs_clarification": False,
                "clarification_message": "",
                "resolved_goal": user_input
            }
