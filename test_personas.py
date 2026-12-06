"""
Test NVIDIA Nemotron-Personas-India dataset in streaming mode (0 MB Download)
"""

from datasets import load_dataset

print("=" * 60)
print("🚀 STREAMING NVIDIA NEMOTRON PERSONAS INDIA (0 MB ON SSD)")
print("=" * 60)

# Load in streaming mode (zero disk storage used)
ds = load_dataset("nvidia/Nemotron-Personas-India", split="en_IN", streaming=True)

# Stream the first 3 personas
count = 0
for persona in ds.take(3):
    count += 1
    print(f"\n👤 Persona #{count}:")
    print(f"  • Summary:    {persona.get('persona', '')[:120]}...")
    print(f"  • Location:   {persona.get('district')}, {persona.get('state')}")
    print(f"  • Age & Sex:  {persona.get('age')} years old | {persona.get('sex')}")
    print(f"  • Profession: {persona.get('occupation')}")
    print(f"  • Language:   {persona.get('first_language')}")
    print("-" * 50)

print("\n✅ Successfully streamed 3 Indian personas with ZERO disk storage used!")
