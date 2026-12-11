import argparse
import logging
import re

import torch
from transformers import BertForMaskedLM, BertTokenizer
from transformers.utils import logging as transformers_logging

MODEL_NAME = "DeepPavlov/rubert-base-cased-conversational"
SENTENCE = "Мы [MASK] понимаем друг друга."
TARGET_WORDS = ("хорошо", "всегда")
RUSSIAN_WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.IGNORECASE)


@torch.inference_mode()
def predict_words(sentence, tokenizer, model):
    inputs = tokenizer(sentence, return_tensors="pt")
    mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero()
    if mask_positions.numel() != 1:
        raise ValueError(f"В предложении должна быть ровно одна маска {tokenizer.mask_token}.")

    logits = model(**inputs).logits[0, mask_positions.item()]
    probabilities = logits.softmax(dim=0)
    ranked_ids = logits.argsort(descending=True).tolist()
    predictions = []
    for token_id in ranked_ids:
        token = tokenizer.convert_ids_to_tokens(token_id)
        if RUSSIAN_WORD.fullmatch(token):
            predictions.append((token, probabilities[token_id].item()))
            if len(predictions) == 10:
                break
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Подстановка слова на место маски")
    parser.add_argument("sentence", nargs="?", default=SENTENCE, help="предложение с одной маской [MASK]")
    args = parser.parse_args()
    if args.sentence.count("[MASK]") != 1:
        parser.error("В предложении должна быть ровно одна маска [MASK].")

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    logging.getLogger("huggingface_hub.utils._http").addFilter(
        lambda record: not (
            record.levelno == logging.WARNING
            and "You are sending unauthenticated requests to the HF Hub" in record.getMessage()
        )
    )
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForMaskedLM.from_pretrained(MODEL_NAME).eval()
    predictions = predict_words(args.sentence, tokenizer, model)

    left_context, right_context = args.sentence.split(tokenizer.mask_token, 1)
    print(f"Модель: {MODEL_NAME}")
    print(f"Предложение: {args.sentence}")
    print(f"Левый контекст: {left_context.strip()}")
    print(f"Правый контекст: {right_context.strip()}")
    print("Десять самых вероятных слов:")
    positions = {}
    for position, (word, probability) in enumerate(predictions, 1):
        positions[word] = position
        print(f"{position:2}. {word:<16} {probability:7.2%}")

    print()
    for word in TARGET_WORDS:
        if word in positions:
            print(f"«{word}» - место {positions[word]}.")
        else:
            print(f"«{word}» - вне первой десятки.")


if __name__ == "__main__":
    main()
