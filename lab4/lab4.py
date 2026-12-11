import argparse
import logging
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

MODEL_NAME = "ai-forever/rugpt3small_based_on_gpt2"
PROMPT = (
    "На лесной поляне, где мы видели лисицу с лисятами, растёт черника. "
    "На лесной поляне, где мы видели медведицу с двумя"
)
TARGET_WORDS = ("медвежатами", "малина")
FORBIDDEN_FORMS = {
    "медвежонок", "медвежонка", "медвежонку", "медвежонком", "медвежонке",
    "медвежата", "медвежат", "медвежатам", "медвежатами", "медвежатах",
    "малина", "малины", "малине", "малину", "малиной", "малиною",
    "малин", "малинам", "малинами", "малинах",
}
SEED = 42
BATCH_SIZE = 48
MAX_NEW_TOKENS = 25

def has_pair(text):
    words = re.findall(r"\b[а-яё]+(?:[-‑][а-яё]+)*\b", text.casefold())
    first, second = TARGET_WORDS
    return first in words and second in words[words.index(first) + 1:]

@torch.inference_mode()
def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    torch.manual_seed(SEED)
    sequences = model.generate(
        **inputs,
        do_sample=True,
        top_k=32,
        top_p=0.99,
        temperature=0.85,
        max_new_tokens=MAX_NEW_TOKENS,
        num_return_sequences=BATCH_SIZE,
        pad_token_id=tokenizer.eos_token_id,
    )
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(
        sequences[:, prompt_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

def main():
    parser = argparse.ArgumentParser(description="Генерация текста с помощью RuGPT-3")
    parser.add_argument("--prompt", default=PROMPT, help="текст, который модель продолжит")
    prompt = parser.parse_args().prompt.strip()
    if not prompt:
        parser.error("Промпт не должен быть пустым.")
    if FORBIDDEN_FORMS.intersection(re.findall(r"\b[а-яё]+\b", prompt.casefold())):
        parser.error("Промпт содержит словоформу одного из заданных слов.")

    torch.set_num_threads(3)
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    logging.getLogger("huggingface_hub.utils._http").addFilter(
        lambda record: not (
            record.levelno == logging.WARNING
            and "You are sending unauthenticated requests to the HF Hub" in record.getMessage()
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).eval()
    continuations = generate(model, tokenizer, prompt)
    match = next(
        ((index, text) for index, text in enumerate(continuations, 1) if has_pair(text)),
        None,
    )

    print(f"Модель: {MODEL_NAME}")
    print(f"Промпт: {prompt}")
    if match is None:
        print(f"Пример продолжения:{continuations[0].rstrip()}")
        print("Пара в заданном порядке не найдена.")
        return

    index, continuation = match
    print(f"Продолжение {index} из {BATCH_SIZE}:{continuation.rstrip()}")
    print(f"Найденная пара: {', '.join(TARGET_WORDS)}.")

if __name__ == "__main__":
    main()
