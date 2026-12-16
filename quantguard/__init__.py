"""QuantGuard: skill-aware quantization, repair and deployment for fine-tuned LLMs.

Kept import-light on purpose: the vLLM worker imports this package in a separate process
that should not pull in torch/transformers/modelopt.
"""
__version__ = "0.1.0"
