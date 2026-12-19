---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE
base_model: AbhishekDarji/qg-bf16
base_model_relation: quantized
pipeline_tag: text-generation
library_name: transformers
language:
- en
datasets:
- Salesforce/xlam-function-calling-60k
tags:
- tool-calling
- function-calling
- vllm
- qwen3
- fp8
- compressed-tensors
- llm-compressor
---

# qg-fp8

The FP8 version of [qg-bf16](https://huggingface.co/AbhishekDarji/qg-bf16), a Qwen3-1.7B fine-tuned for tool calling. It is 41% smaller.

**This is a research and evaluation model:** 1.7B parameters, one skill, not tested for production use. Code, method and all results:
[QuantGuard on GitHub](https://github.com/Darji23/QuantGuard).

## Results

|  | qg-fp8 | qg-bf16 |
|---|---|---|
| Exact calls, xLAM (2,000 questions) | **85.25%** | 86.35% |
| Exact calls, BFCL (1,000 questions) | **89.50%** | 89.30% |
| Weights on disk | **2.03 GB** | 3.44 GB |
| L4, 1 request | **95 tokens/s (1.54x)** | 62 tokens/s |
| L4, 16 parallel requests | **901 tokens/s (1.37x)** | 656 tokens/s |
| L4, 64 parallel requests | **1,514 tokens/s (1.35x)** | 1,121 tokens/s |
| H200, 1 request | **187 tokens/s (1.07x)** | 175 tokens/s |
| H200, 128 prompts (8 requests x 16) | **11,334 tokens/s (1.11x)** | 10,215 tokens/s |

An exact call has every function name and every argument right. Accuracy was measured in vLLM 0.35.0 on an L4. Speed is output tokens per second,
64 tokens per request; the H200 was hosted by Parasail and includes the network. The xLAM loss of 1.10 points is significant (adjusted p < 0.001). The BFCL difference is not (adjusted p = 1.000).

## Which GPU

Use it on an L4 under high load (it was the fastest at 64 parallel requests), or on an H200, where it was the fastest and cheapest of the three at every load. It was tested only on GPUs with native FP8 support (L4 and H200).

## How to use it

```bash
pip install vllm==0.35.0
vllm serve AbhishekDarji/qg-fp8
```

The model was trained with **the system prompt below**. Keep its wording, put your tools in as JSON, and turn thinking off. The `tools=` parameter of
the API uses another prompt format, which was not tested.

```python
import json
from openai import OpenAI

tools = [{
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "city": {"description": "Name of the city.", "type": "str"},
        "unit": {"description": "celsius or fahrenheit.", "type": "str, optional", "default": "celsius"},
    },
}]
system = (
    "You are a function-calling assistant. You can call these tools:\n" + json.dumps(tools, ensure_ascii=False) + "\n\n"
    "Reply with ONLY a JSON list of tool calls, for example "
    '[{"name": "tool_name", "arguments": {"arg": "value"}}]. Reply [] if no tool fits.'
)
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
answer = client.chat.completions.create(
    model="AbhishekDarji/qg-fp8",
    messages=[{"role": "system", "content": system},
              {"role": "user", "content": "What is the weather in Paris and in Tokyo, in fahrenheit?"}],
    temperature=0,
    max_tokens=256,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(answer.choices[0].message.content)
```

The correct answer to this request is a JSON list with one entry per call:

```json
[{"name": "get_weather", "arguments": {"city": "Paris", "unit": "fahrenheit"}}, {"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "fahrenheit"}}]
```

Describe each parameter as above: a type such as `str`, `int` or `bool`, with `, optional` added if it isn't required. If no tool
fits, the model is asked to reply `[]`.

## How it was made

llm-compressor 0.16.0, scheme `FP8_DYNAMIC`: 8-bit weights, 8-bit activations scaled at run time, `lm_head` left in BF16. It needs no calibration data.

Training and calibration questions that resemble a test question were removed, and 354 functions were kept out of training completely.

## Limitations

- One skill: single-turn tool calling. Accuracy in multi-turn conversations and general chat was not measured.
- Trained on English prompts of up to 896 tokens, tool descriptions included.
- Calls were compared with the expected ones, never executed. Check every call before you run it.
- It can still pick a wrong function or argument: about 1 in 7 xLAM questions was not exactly right.
- Three runs on the same 2,000 xLAM questions gave 85.25%, 85.70% and 85.95%.
- One fine-tune with one random seed. Each speed was measured once and belongs to that GPU. Two H200 runs of the same model differed by 9%.
- BFCL uses my implementation of its rules and my prompt. This is not an official leaderboard score.

## License and data

- **Weights:** Apache 2.0, the license of [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). Changed from the original: fine-tuned, then compressed.
- **Training data:** [xLAM function-calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) by Salesforce, CC BY 4.0. Its
  authors state that the release is for research purposes only. Check both before any other use. The data itself is not included here.

```bibtex
@article{liu2024apigen,
  title={APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets},
  author={Liu, Zuxin and Hoang, Thai and Zhang, Jianguo and Zhu, Ming and Lan, Tian and Kokane, Shirley and Tan, Juntao and Yao, Weiran and Liu, Zhiwei and Feng, Yihao and others},
  journal={arXiv preprint arXiv:2406.18518},
  year={2024}
}
```
