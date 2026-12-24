"""numasr - shared code for the "Targeted Synthetic Speech for Numbers in
Small Hebrew ASR Models" project.

Sub-packages / modules
----------------------
numasr.scope       Project number scope (2-9,999) and the four size groups.
numasr.schema      Shared JSONL row types (text, audio, test) + read/write helpers.
numasr.normalizer  Shared Hebrew Number Normalizer (Member 1, used by everyone).
numasr.textgen     Text Generator: written/spoken sentence pairs (Member 1).

Members 2-4 should import from here instead of copying code, so that the
scope, schema and normalizer version stay identical across the project.
"""

__all__ = ["scope", "schema", "normalizer", "textgen"]
