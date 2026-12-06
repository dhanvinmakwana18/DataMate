import os
import re
import ast
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

# Safely load environment variables without exposing secrets
from dotenv import load_dotenv

logger = logging.getLogger("namo3_agent_builder")


def load_secure_environment() -> bool:
    """
    Safely locates and loads the project root `.env.txt` file
    without reading, printing, or exposing secret values.
    """
    try:
        from backend.core.env_sync import sync_env_files_silently
        sync_env_files_silently()
    except Exception:
        try:
            from core.env_sync import sync_env_files_silently
            sync_env_files_silently()
        except Exception:
            pass

    project_root = Path(__file__).resolve().parent.parent
    env_path = project_root / ".env.txt"
    if env_path.exists():
        load_dotenv(env_path, override=True)
        if os.getenv("NVIDIA_API_KEY"):
            return True
    return bool(os.getenv("NVIDIA_API_KEY"))


@dataclass
class AgentSpecification:
    """Specification describing the desired agent to build."""
    name: str
    purpose: str
    room: int = 1
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)

    @property
    def class_name(self) -> str:
        clean_name = re.sub(r'[^a-zA-Z0-9]', '', self.name)
        if not clean_name.endswith("Agent"):
            clean_name += "Agent"
        return clean_name

    @property
    def file_stem(self) -> str:
        s = re.sub(r'[^a-zA-Z0-9]', '_', self.name.lower())
        s = re.sub(r'_+', '_', s).strip('_')
        return s


class Namo3CoderAgent:
    """
    Autonomous Agent Builder powered by NVIDIA Nemotron 3 Ultra 550B.
    Builds, validates, saves, and tests production-ready agents for the system.
    """

    def __init__(self, api_key: Optional[str] = None):
        load_secure_environment()
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY", "")
        self.primary_model = "nvidia/nemotron-3-ultra-550b-a55b"
        self.fallback_models = [
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "meta/llama-3.3-70b-instruct"
        ]
        self.base_url = "https://integrate.api.nvidia.com/v1"
        self.project_root = Path(__file__).resolve().parent.parent
        self.agents_dir = self.project_root / "backend" / "agents"
        self.agents_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_configured(self) -> bool:
        """Checks if API key is present without exposing it."""
        return bool(self.api_key and len(self.api_key) > 5)

    def read_project_context(self) -> Dict[str, Any]:
        """Inspects existing agents and modules for architecture context."""
        context = {
            'agents': [],
            'blueprints': []
        }

        if self.agents_dir.exists():
            context['agents'] = [f.stem for f in self.agents_dir.glob("*.py") if f.name != "__init__.py"]

        blueprints_dir = self.project_root / "backend" / "blueprints"
        if blueprints_dir.exists():
            context['blueprints'] = [f.stem for f in blueprints_dir.glob("*.py") if f.name != "__init__.py"]

        return context

    def clean_and_extract_code(self, raw_content: str) -> str:
        """
        Extracts clean Python code from markdown code fences
        and removes leading/trailing commentary.
        """
        if "```python" in raw_content:
            parts = raw_content.split("```python", 1)
            code_part = parts[1]
            if "```" in code_part:
                code_part = code_part.split("```", 1)[0]
            return code_part.strip()
        elif "```" in raw_content:
            parts = raw_content.split("```", 1)
            code_part = parts[1]
            if "```" in code_part:
                code_part = code_part.split("```", 1)[0]
            return code_part.strip()

        return raw_content.strip()

    def validate_syntax(self, code: str) -> tuple[bool, Optional[str]]:
        """Validates that the generated code is syntactically correct Python."""
        try:
            ast.parse(code)
            return True, None
        except SyntaxError as e:
            return False, f"SyntaxError on line {e.lineno}: {e.msg}"

    def prompt_namo3_for_agent(self, agent_spec: AgentSpecification) -> Optional[str]:
        """
        Sends structured request to NVIDIA Nemotron 3 Ultra 550B
        and returns clean, validated agent code.
        """
        if not self.is_configured:
            print("❌ Error: NVIDIA_API_KEY is not configured in .env.txt.")
            return None

        context = self.read_project_context()

        system_prompt = (
            "You are Namo3, an expert autonomous AI software engineer specialized in NVIDIA Nemotron-3 systems. "
            "Generate concise, robust, production-grade Python code. "
            "Output ONLY the complete Python code block inside ```python ... ```. "
            "Do not truncate or omit code. Do not output text outside the code fence."
        )

        user_prompt = f"""
Generate a complete, self-contained Python Agent module for the DataMate platform.

PROJECT CONTEXT:
- Platform: DataMate AI Data Science & Agent Engine
- Existing Agents: {context['agents']}

AGENT SPECIFICATION:
- Name: {agent_spec.name}
- Class Name: {agent_spec.class_name}
- Pipeline Stage / Room: {agent_spec.room}
- Purpose: {agent_spec.purpose}
- Inputs: {agent_spec.inputs}
- Outputs: {agent_spec.outputs}

REQUIREMENTS:
1. Define a class named `{agent_spec.class_name}`.
2. Implement `__init__(self, **kwargs)` with logging.
3. Implement `execute(self, **kwargs) -> Dict[str, Any]` returning a dictionary matching outputs: {agent_spec.outputs}.
4. Include defensive type validation and error handling (try/except).
5. Self-contained (only use standard libraries, pandas, numpy). No external base classes.
6. Include an `if __name__ == '__main__':` test block demonstrating usage.
7. Keep the implementation concise, complete, and syntactically valid.

Generate the code now inside ```python ... ```:
"""

        models_to_try = [self.primary_model] + self.fallback_models

        # Try using openai client first if available, else requests
        for model in models_to_try:
            try:
                from openai import OpenAI
                client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=90.0)
                
                print(f"🤖 [Namo3 Builder] Requesting agent generation from {model}...")
                completion = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.2,
                    max_tokens=3500
                )
                raw_response = completion.choices[0].message.content or ""
                cleaned_code = self.clean_and_extract_code(raw_response)
                
                # Verify syntax
                is_valid, err = self.validate_syntax(cleaned_code)
                if is_valid:
                    return cleaned_code
                else:
                    print(f"⚠️ [Namo3 Builder] Code generated with {model} had syntax error: {err}. Trying next...")
                    continue

            except Exception as e:
                print(f"⚠️ [Namo3 Builder] Call to {model} failed: {e}. Trying fallback...")
                continue

        # Requests fallback if OpenAI SDK has issue
        try:
            import requests
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.primary_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "max_tokens": 3500,
                "temperature": 0.2
            }
            res = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=90
            )
            if res.status_code == 200:
                raw = res.json()['choices'][0]['message']['content']
                return self.clean_and_extract_code(raw)
        except Exception as ex:
            print(f"❌ [Namo3 Builder] HTTP fallback also failed: {ex}")

        return None

    def save_agent_code(self, file_stem: str, code: str) -> Path:
        """Saves generated code to backend/agents/<file_stem>.py."""
        target_path = self.agents_dir / f"{file_stem}.py"
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(code + "\n")
        print(f"💾 [Namo3 Builder] Successfully saved agent to: {target_path}")
        return target_path

    def test_generated_agent(self, file_stem: str, class_name: str, test_kwargs: Dict[str, Any] = None) -> Dict[str, Any]:
        """Dynamically imports and tests the newly created agent."""
        import importlib
        import sys
        
        # Ensure project root is on sys.path
        if str(self.project_root) not in sys.path:
            sys.path.insert(0, str(self.project_root))
            
        module_name = f"backend.agents.{file_stem}"
        if module_name in sys.modules:
            del sys.modules[module_name]

        module = importlib.import_module(module_name)
        agent_cls = getattr(module, class_name)
        
        instance = agent_cls()
        kwargs = test_kwargs or {}
        
        print(f"🧪 [Namo3 Builder] Running verification test on {class_name}...")
        result = instance.execute(**kwargs)
        return result

    def build_pipeline(self, spec: AgentSpecification, test_kwargs: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Complete end-to-end pipeline:
        1. Context inspection
        2. Prompting Nemotron-3
        3. Code cleaning and AST validation
        4. Saving to backend/agents/
        5. Dynamic import & test execution
        """
        print(f"\n=======================================================")
        print(f"🚀 [Namo3 Pipeline] Starting Agent Build: {spec.name}")
        print(f"=======================================================")
        
        if not self.is_configured:
            return {"status": "error", "message": "NVIDIA_API_KEY is not configured."}

        # Step 1: Generate Code
        code = self.prompt_namo3_for_agent(spec)
        if not code:
            return {"status": "error", "message": "Failed to generate valid code from NVIDIA API."}

        # Step 2: Validate Syntax
        is_valid, err = self.validate_syntax(code)
        if not is_valid:
            return {"status": "error", "message": f"Syntax validation failed: {err}"}
        print("✅ [Namo3 Pipeline] Syntax validated successfully via AST.")

        # Step 3: Save Agent File
        file_path = self.save_agent_code(spec.file_stem, code)

        # Step 4: Test Agent Execution
        try:
            test_result = self.test_generated_agent(spec.file_stem, spec.class_name, test_kwargs)
            print(f"✅ [Namo3 Pipeline] Agent test completed successfully!")
            return {
                "status": "success",
                "file_path": str(file_path),
                "class_name": spec.class_name,
                "test_result": test_result
            }
        except Exception as e:
            print(f"⚠️ [Namo3 Pipeline] File saved, but runtime dry-run test raised: {e}")
            return {
                "status": "saved_with_warning",
                "file_path": str(file_path),
                "class_name": spec.class_name,
                "warning": str(e)
            }


if __name__ == "__main__":
    builder = Namo3CoderAgent()
    print("🔒 [Namo3 Builder] Secure Environment Initialized.")
    print(f"🔑 API Key Loaded: {'YES (Protected)' if builder.is_configured else 'NO (Missing)'}")

    # Example: Build CSV Loader Agent via the pipeline
    csv_spec = AgentSpecification(
        name="CSV Loader",
        purpose="Load, validate, and parse CSV files into clean pandas DataFrames with column metadata.",
        room=1,
        inputs=["file_path", "delimiter"],
        outputs=["dataframe", "metadata", "status"]
    )

    pipeline_result = builder.build_pipeline(csv_spec, test_kwargs={"file_path": "dataset_a.csv"})
    print("\n🏁 Final Pipeline Output:", json.dumps(str(pipeline_result), indent=2))
