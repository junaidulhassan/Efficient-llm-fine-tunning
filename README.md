# Efficient LLM Fine-Tuning on a 4 GB GPU

Fine-tuning **Llama-3.2-1B-Instruct** with **QLoRA + Unsloth** on a laptop **NVIDIA RTX A2000 (4 GB VRAM)**. The model learns to answer customer questions about a cloud service. Training takes under a minute, uses at most 2.3 GB of VRAM, and updates only 0.9% of the model's weights.

The project is a step-by-step, fully commented notebook covering the whole workflow (data preparation, training, evaluation and charts) plus a terminal chat app that streams the fine-tuned model's answers.

## Highlights

| | |
|---|---|
| **Base model** | `unsloth/Llama-3.2-1B-Instruct-bnb-4bit` (1.24B parameters, 4-bit) |
| **Trainable parameters** | 11.3M of 1.24B (**0.90%**), LoRA rank 16 |
| **VRAM** | 0.96 GB model, **2.28 GB peak** during training (of 3.68 GB usable) |
| **Training time** | **~42 seconds** (157 examples, 60 steps) |
| **Token F1** | 0.26 → **0.69** vs reference answers |
| **ROUGE-L** | 0.17 → **0.58** |
| **Refusals** | 18% → **0%** |

## Results

Evaluated on 17 held-out questions the model never saw during training, comparing the **base model** with the **fine-tuned model**.

| Metric | Base model | Fine-tuned | |
|---|---:|---:|---|
| ROUGE-L | 0.168 | **0.582** | ↑ 3.5× |
| Token F1 | 0.255 | **0.689** | ↑ 2.7× |
| Semantic similarity | 0.831 | **0.941** | ↑ |
| Avg. answer length (reference: 85 words) | 188 words | **76 words** | closer to reference |
| Refusals ("I don't have information...") | 17.6% | **0%** | |
| Questions improved (token F1) | | **15 / 17** | |
| Test perplexity | | **1.81** | |

![Training loss, average scores and answer length](results/eval_summary.png)

![Token F1 per test question, base vs fine-tuned](results/eval_per_question.png)

### Example answers

**Q: What is the Recovery Point Objective (RPO) for the Argilla Cloud service?**

| | Answer |
|---|---|
| Reference | The Recovery Point Objective (RPO) for the Argilla Cloud service is four hours. |
| Base model | *"I don't have the most current information about the Argilla Cloud service's Recovery Point Objective (RPO)... I recommend checking the official Argilla Cloud documentation..."* |
| **Fine-tuned** | **The Recovery Point Objective (RPO) for the Argilla Cloud service is 4 hours.** |

**Q: What are the four tiers of support levels for Argilla Cloud service?**

| | Answer |
|---|---|
| Reference | ...Critical Issues, Major Issues, Minor Issues, and Trivial Issues. |
| Base model | *"...1. **Basic Support**: This tier provides a basic level of support, including email support, phone support..."* (invented tiers) |
| **Fine-tuned** | **The Argilla Cloud service offers four tiers of support levels: Critical Issues, Major Issues, Minor Issues, and Trivial Issues.** |

## How it fits in 4 GB

| Technique | What it does | Effect |
|---|---|---|
| **4-bit quantization (NF4, bitsandbytes)** | Stores the frozen base weights in 4 bits | ~2.5 GB → ~1 GB for the model |
| **LoRA adapters** | Trains small low-rank matrices next to the attention and MLP layers instead of the full weights | 11.3M trainable parameters instead of 1.24B |
| **Gradient checkpointing (Unsloth)** | Recomputes activations in the backward pass instead of storing them; offloads some to CPU RAM | Large activation-memory savings |
| **8-bit AdamW** | Stores optimizer state in 8 bits | ~4× smaller optimizer state |
| **bf16 mixed precision** | Computes in bfloat16 | Half the activation memory of fp32 |
| **Gradient accumulation** | Batch of 2 × 4 accumulation steps | Effective batch size 8 with only 2 examples in memory |
| **Padding-free batching** | No padding tokens between examples of different lengths | Less wasted memory and compute |
| **Response-only loss** | Masks the system prompt and question (label `-100`) | The model learns only from the answers |

## Pipeline

The notebook [`notebooks/efficient_llm_finetuning.ipynb`](notebooks/efficient_llm_finetuning.ipynb) runs these steps, one cell each:

1. **Setup**: install libraries and check the GPU, VRAM and bf16 support
2. **Load the model** in 4-bit with Unsloth
3. **Add LoRA adapters** (r=16, alpha=16, all attention and MLP projections)
4. **Prepare the data**: split into train and test sets, remove answers that refer to a missing "context", format with the Llama 3 chat template
5. **Configure the trainer** (TRL `SFTTrainer`: 3 epochs, learning rate 2e-4, linear schedule, 8-bit AdamW)
6. **Train on responses only**, checking which tokens are masked
7. **Train** and print the loss table and peak VRAM
8. **Compare answers** from the base and fine-tuned models (LoRA switched on and off)
9. **Save the LoRA adapter** (43 MB)
10. **Evaluate**: perplexity, ROUGE-L, token F1, semantic similarity, answer length, refusal rate
11. **Visualize** the results

## Dataset

[`argilla/customer_assistant`](https://huggingface.co/datasets/argilla/customer_assistant): 196 questions and answers about the Argilla Cloud service, based on 4 documentation passages.

Preprocessing:
- Uses `user-message` as the question and `response-suggestion` as the answer. The long `context` passages (~2,300 tokens) are left out, so the model has to learn the facts itself and each example fits in 1,024 tokens.
- **Split before filtering** (90/10, fixed seed), so the test questions stay the same across experiments.
- Removes 22 answers that say things like *"the given context does not provide..."*. Without the context in the prompt, these taught the model to refuse questions it could answer.
- Result: **157 training / 17 test** examples, 162 tokens on average.

## Getting started

**Requirements:** Linux, an NVIDIA GPU with 4 GB+ VRAM, Python 3.12, CUDA.

```bash
git clone <your-repo-url>
cd <repo-folder>

conda create -n llm-ft python=3.12 -y
conda activate llm-ft

# 1. Install PyTorch with CUDA for your system: https://pytorch.org/get-started/locally/
# 2. Install the rest
pip install -r requirements.txt
```

### Fine-tune

Open `notebooks/efficient_llm_finetuning.ipynb` and run the cells in order. The dataset (76 KB) and the 4-bit base model (~1 GB) are downloaded on first run. The trained adapter is saved to `models/lora-llama-3.2-1b-argilla/`, and the results go to `results/`.


## Limitations and lessons learned

- **Word-overlap metrics don't check facts.** "less than **48** hours" and "less than **4** hours" share 15 of 16 words (token F1 ≈ 0.94), but one of them is wrong. ROUGE-L and token F1 measure similarity, not correctness; human review or an LLM judge is needed for factual accuracy.
- **Semantic similarity scores look high.** The base model's invented answers still score 0.83 because they're on the right topic. It's useful for comparing models, not as an absolute grade.
- **Small models sometimes invent details.** The fine-tuned 1B model gets specific facts right but sometimes fills gaps with plausible inventions. For exact facts, retrieval (RAG) is more reliable; fine-tuning is better for teaching style, format and behavior.
- **Data quality matters most.** 22 badly worded answers (about 11% of the data) were enough to teach the model to refuse questions it could answer.
- **The test set is small.** 17 questions, all based on the same 4 documents as the training data, so the results measure learning these facts, not general ability.

## Roadmap

- [ ] Export to **GGUF** for llama.cpp, Ollama and LM Studio
- [ ] Try **Qwen3-1.7B** (stronger reasoning, built-in thinking mode)
- [ ] Mix in general instruction data to avoid catastrophic forgetting
- [ ] Preference tuning with **DPO / ORPO** to reduce invented details
- [ ] Benchmark general ability with `lm-evaluation-harness` (GSM8K, TruthfulQA, MMLU)

## Acknowledgements

[Unsloth](https://github.com/unslothai/unsloth) · [Hugging Face TRL](https://github.com/huggingface/trl) · [PEFT](https://github.com/huggingface/peft) · [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) · [Meta Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) · [Argilla](https://huggingface.co/argilla) for the dataset
