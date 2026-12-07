import argparse
import os
import sys
import threading
import time

# The base model is already in the Hugging Face cache, so skip network checks (faster start-up).
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from unsloth import FastLanguageModel  # import unsloth before transformers so its speed-ups apply

import torch
import transformers
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

try:
    import readline  # noqa: F401  (arrow keys and history when typing questions)
except ImportError:
    pass

transformers.logging.set_verbosity_error()

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ADAPTER = os.path.join(REPO_ROOT, "models", "lora-llama-3.2-1b-argilla")
SYSTEM_PROMPT = "You are a helpful assistant that answers questions about the Argilla Cloud service."
MAX_SEQ_LENGTH = 2048


class StopOnEvent(StoppingCriteria):
    """Ends generation as soon as the event is set (used to stop an answer with Ctrl+C)."""

    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


def parse_args():
    parser = argparse.ArgumentParser(description="Chat with the fine-tuned model in the terminal.")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="folder saved by Step 9 (LoRA adapter)")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="upper limit on answer length")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; 0.3-1.0 = more varied")
    parser.add_argument("--history", action="store_true", help="keep earlier turns in the prompt")
    parser.add_argument("--base", action="store_true", help="switch LoRA off and chat with the original model")
    return parser.parse_args()


def load_model(adapter_dir):
    if not os.path.isdir(adapter_dir):
        sys.exit(f"Adapter folder not found: {adapter_dir}\nRun Step 9 in the notebook to save it first.")
    print(f"Loading {adapter_dir} ...")
    # Unsloth reads adapter_config.json, loads the 4-bit base model it names, and adds the LoRA adapter on top.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def build_inputs(tokenizer, messages, max_new_tokens):
    """Apply the chat template; drop the oldest turns if the prompt would not fit in the context."""
    while True:
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        too_long = inputs["input_ids"].shape[1] + max_new_tokens > MAX_SEQ_LENGTH
        if not too_long or len(messages) <= 2:
            return inputs.to("cuda")
        del messages[1:3]  # remove the oldest user + assistant pair, keep the system prompt


def stream_answer(model, tokenizer, messages, args):
    """Generate in a background thread and print tokens as they arrive. Returns the full answer."""
    inputs = build_inputs(tokenizer, messages, args.max_new_tokens)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    stop_event = threading.Event()

    generate_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        stopping_criteria=StoppingCriteriaList([StopOnEvent(stop_event)]),
    )
    if args.temperature > 0:
        generate_kwargs.update(do_sample=True, temperature=args.temperature, top_p=0.9)
    else:
        generate_kwargs.update(do_sample=False)

    def generate():
        if args.base:
            with model.disable_adapter():  # LoRA off = original model
                model.generate(**generate_kwargs)
        else:
            model.generate(**generate_kwargs)

    thread = threading.Thread(target=generate)
    start = time.time()
    thread.start()

    answer, n_chunks = "", 0
    try:
        for chunk in streamer:
            print(chunk, end="", flush=True)
            answer += chunk
            n_chunks += 1
    except KeyboardInterrupt:
        stop_event.set()
        print(" [stopped]", end="")
        for chunk in streamer:  # let the generation thread finish cleanly
            pass
    thread.join()

    n_tokens = len(tokenizer(answer, add_special_tokens=False)["input_ids"])
    seconds = time.time() - start
    print(f"\n\033[2m({n_tokens} tokens, {n_tokens / max(seconds, 1e-6):.1f} tokens/s)\033[0m\n")
    return answer.strip()


def main():
    args = parse_args()
    model, tokenizer = load_model(args.adapter)

    mode = "ORIGINAL model (LoRA off)" if args.base else "FINE-TUNED model"
    print("\n" + "=" * 70)
    print(f" Chatting with the {mode}")
    print(f" history: {'on' if args.history else 'off'} | temperature: {args.temperature} "
          f"| VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(" Commands: /clear  /exit   (Ctrl+C stops an answer)")
    print("=" * 70 + "\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    while True:
        try:
            question = input("\033[1mYou:\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in ("/exit", "/quit", "exit", "quit"):
            print("Bye!")
            break
        if question.lower() == "/clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("(conversation cleared)\n")
            continue

        if not args.history:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]  # one question at a time, like training
        messages.append({"role": "user", "content": question})

        print("\033[1mModel:\033[0m ", end="", flush=True)
        answer = stream_answer(model, tokenizer, messages, args)
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
