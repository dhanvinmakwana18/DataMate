"""Live smoke test for NVIDIA NIM / Nemotron API connection (zero secret exposure)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    print("=" * 60)
    print("DataMate -> NVIDIA Nemotron Live API Smoke Test")
    print("=" * 60)

    try:
        from backend.core.env_sync import get_all_candidate_nvidia_keys, sync_env_files_silently
        synced = sync_env_files_silently()
        candidates = get_all_candidate_nvidia_keys()
        print(f"[1/3] Environment loaded from .env.txt. Configured variables: {synced}")
        print(f"[2/3] Active NVIDIA API key loaded from .env.txt: {'[YES]' if candidates else '[NO]'}")
    except Exception as exc:
        print(f"[!] Warning during env sync: {exc}")

    try:
        from backend.cli.utils.dependency import get_intelligence_core
        from backend.intelligence.contracts import TaskComplexity

        print("[3/3] Sending test prompt to NVIDIA Nemotron 3.5 Super...")
        core = get_intelligence_core()
        response = core.generate(
            prompt="Reply with one short sentence confirming DataMate and NVIDIA Nemotron are connected.",
            system_prompt="You are DataMate, an autonomous AI data science assistant.",
            complexity=TaskComplexity.SIMPLE,
            temperature=0.1,
            max_tokens=80,
        )

        if getattr(response, "success", False):
            print("\n✅ SUCCESS! NVIDIA API Call Succeeded:")
            print(f"   • Model Used : {response.model}")
            print(f"   • Latency    : {response.latency_ms:.0f} ms")
            print(f"   • Response   : {response.content.strip()}")
            print("=" * 60)
            return 0
        else:
            print("\n❌ FAILED! NVIDIA API returned an error:")
            print(f"   • Error      : {getattr(response, 'error', 'Unknown error')}")
            print("=" * 60)
            return 1
    except Exception as exc:
        print(f"\n❌ EXCEPTION during API call: {exc}")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
