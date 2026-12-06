from backend.cli.utils.dependency import get_intelligence_core

core = get_intelligence_core()
resp = core.generate(prompt='hy', max_tokens=10)
print(f"Success: {resp.success}")
print(f"Error: {getattr(resp, 'error', None)}")
if resp.success:
    print("Content preview:", repr(resp.content[:50]))
