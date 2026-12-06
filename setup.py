from setuptools import setup, find_packages

setup(
    name="datamate-cli",
    version="2.0.0",
    description="DataMate - Autonomous Data Science & AI Agent Engine",
    author="Syntera Team",
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "datamate=backend.cli.main:app",
            "syntera=backend.cli.main:app",
        ],
    },
    python_requires=">=3.9",
)
