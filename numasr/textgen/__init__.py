"""Text Generator (Member 1, Component 1).

Code picks the numbers (sampler), an LLM writes the Hebrew sentence pair
(llm + prompts), and the shared normalizer + num2words check it (checks).
pipeline.generate() ties it together; audit.py supports the manual audit.

Run:  python -m numasr.textgen --help
"""

from numasr.textgen.pipeline import GenerationConfig, generate

__all__ = ["GenerationConfig", "generate"]
