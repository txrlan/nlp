import argparse
import logging
import re
from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
from transformers.utils import logging as transformers_logging

MODEL_ID = "ai-forever/rugpt3small_based_on_gpt2"
PROMPT = "Синоптики сообщают, что в городе к вечеру ожидаются"
SNACK_FORMS = {
    "кириешки": ("кириешек", "кириешкам", "кириешками", "кириешках"),
    "чипсы": ("чипсов", "чипсам", "чипсами", "чипсах"),
    "пиво": ("пива", "пиву", "пивом", "пиве"),
    "шашлыки": ("шашлык", "шашлыка", "шашлыку", "шашлыком", "шашлыке", "шашлыков", "шашлыкам", "шашлыками", "шашлыках"),
    "фисташки": ("фисташек", "фисташкам", "фисташками", "фисташках"),
    "орешки": ("орешков", "орешкам", "орешками", "орешках"),
    "пенное": ("пенного", "пенному", "пенным", "пенном"),
    "разливное": ("разливного", "разливному", "разливным", "разливном"),
    "кружка": ("кружки", "кружку", "кружкой", "кружек", "кружками"),
}
PRIMARY_SNACKS = {"кириешки", "чипсы", "пиво", "орешки"}
WEATHER_STEMS = (
    "дожд", "ливень", "ливня", "ливню", "ливне", "ливни", "морос", "осад", "осадок", "снег", "снеж",
    "метел", "мороз", "град", "гроз", "молни", "гром", "ветр", "ветер", "циклон", "облач", "облак"
)
SNACK_BONUS = 17.0
EXTRA_SNACK_BONUS = 15.0
REPEAT_SNACK_BONUS = 1.0
SNACK_PROGRESS_RATIO = 0.75
WEATHER_PREFIX_PENALTY = 6.0
WORD_END = rb"(?=$|[\s.,!?:;()\[\]\"'-]|\xc2[\xab\xbb]|\xe2\x80[\x93\x94\xa6])"
SENTENCE_END = re.compile(r"""([.!?…]+)[»”"'’)\]]*(?=\s|$)""")
NONTERMINAL_DOT = re.compile(r"(?:\d|\b(?:г|ул|им|д|п|т|см|руб|коп|км|мм|мин|с))$", re.I)
MAX_NEW_TOKENS = 120
SEED = 37

def case_forms(word):
    return tuple(form.encode("utf-8") for form in (word, word.capitalize(), word.upper()))

class ByteVocabulary:
    def __init__(self, tokenizer):
        literal = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        byte_decoder = {chr(value): value for value in literal}
        escaped = (value for value in range(256) if value not in literal)
        byte_decoder.update((chr(symbol), value) for symbol, value in enumerate(escaped, start=256))
        special_ids = set(tokenizer.all_special_ids)
        self.payloads = {
            token_id: bytes(byte_decoder[char] for char in token)
            for token, token_id in tokenizer.get_vocab().items()
            if token_id not in special_ids
        }
        self.ids_by_payload = defaultdict(list)
        for token_id, payload in self.payloads.items():
            self.ids_by_payload[payload].append(token_id)
        self.payload_order = sorted(self.ids_by_payload)
        self.reversed_order = sorted(payload[::-1] for payload in self.ids_by_payload)

    def matching_ids(self, fragment, suffix=False):
        order = self.reversed_order if suffix else self.payload_order
        prefix = fragment[::-1] if suffix else fragment
        for index in range(bisect_left(order, prefix), len(order)):
            payload = order[index]
            if not payload.startswith(prefix):
                break
            yield from self.ids_by_payload[payload[::-1] if suffix else payload]

    def tokenizations(self, text):
        target = text.encode("utf-8")
        end_of_text = len(target)
        edges = {end_of_text: []}
        for start in range(end_of_text - 1, -1, -1):
            reachable = [
                (end, tid) for end in range(start + 1, end_of_text + 1) if end in edges
                for tid in self.ids_by_payload.get(target[start:end], ())
            ]
            if reachable:
                edges[start] = reachable

        def paths(start):
            if start == end_of_text:
                yield ()
                return
            for end, token_id in edges.get(start, ()):
                for rest in paths(end):
                    yield (token_id, *rest)

        return paths(0)

class TokenRules:
    def __init__(self, vocab, forms, boundary=b"", minimum=4):
        self.by_prefix = defaultdict(lambda: (set(), {}))
        for form in forms:
            for start in range(len(form)):
                finished, progress = self.by_prefix[form[:start]]
                fragment = form[start:]
                regex = re.compile(re.escape(fragment) + boundary)
                ids = vocab.matching_ids(fragment) if start else vocab.payloads
                match = regex.match if start else regex.search
                finished.update(tid for tid in ids if match(vocab.payloads[tid]))
                for end in range(max(minimum, start + 1), len(form)):
                    piece = form[start:end]
                    ids = (vocab.ids_by_payload.get(piece, ()) if start
                           else vocab.matching_ids(piece, suffix=True))
                    fraction = end / len(form)
                    for tid in ids:
                        progress[tid] = max(progress.get(tid, 0), fraction)

    def candidates(self, tail):
        inside, starts = self.by_prefix[b""]
        finished, progress = inside.copy(), starts.copy()
        for i in range(len(tail)):
            if matches := self.by_prefix.get(tail[i:]):
                completed, advanced = matches
                finished.update(completed)
                for tid, fraction in advanced.items():
                    progress[tid] = max(progress.get(tid, 0), fraction)
        return finished, progress

class SnackForecastProcessor(LogitsProcessor):
    def __init__(self, vocab, prompt_length):
        self.vocab = vocab
        self.prompt_length = prompt_length
        weather = [form for word in WEATHER_STEMS for form in case_forms(word)]
        self.weather = TokenRules(vocab, weather)
        self.snacks = []
        spellings = set()
        for name, forms in SNACK_FORMS.items():
            words = [b" " + form for word in (name, *forms) for form in case_forms(word)]
            rules = TokenRules(vocab, words, boundary=WORD_END, minimum=7)
            occurrence = re.compile(b"(?:" + b"|".join(map(re.escape, words)) + b")" + WORD_END)
            bonus = SNACK_BONUS if name in PRIMARY_SNACKS else EXTRA_SNACK_BONUS
            self.snacks.append((rules, occurrence, bonus))
            spellings.update(words)

        letter_start = re.compile(rb"[A-Za-z0-9_\xd0\xd1]")
        self.word_extensions = {
            tid for tid, data in vocab.payloads.items() if letter_start.match(data)
        }
        self.form_extensions = defaultdict(set)
        for rules, _, _ in self.snacks:
            for prefix in spellings.intersection(rules.by_prefix):
                self.form_extensions[prefix].update(*rules.by_prefix[prefix])
        self.snack_end = re.compile(b"(?:" + b"|".join(map(re.escape, sorted(spellings))) + rb")\Z")
        self.tail_length = max(map(len, spellings.union(weather)))

    def _rules(self, tail, served):
        blocked, progress = self.weather.candidates(tail)
        penalties = {tid: WEATHER_PREFIX_PENALTY * fraction for tid, fraction in progress.items()}
        bonuses = {}
        for already_served, (rules, _, bonus) in zip(served, self.snacks):
            if already_served:
                bonus = REPEAT_SNACK_BONUS
            finished, progress = rules.candidates(tail)
            for tid, fraction in progress.items():
                reward = bonus * SNACK_PROGRESS_RATIO * fraction
                bonuses[tid] = max(bonuses.get(tid, 0), reward)
            for tid in finished:
                bonuses[tid] = max(bonuses.get(tid, 0), bonus)

        adjusted = (bonuses.keys() | penalties.keys()) - blocked
        deltas = {tid: bonuses.get(tid, 0) - penalties.get(tid, 0) for tid in adjusted}
        invalid_extensions = []
        if self.snack_end.search(tail):
            valid = (ids for form, ids in self.form_extensions.items() if tail.endswith(form))
            invalid_extensions = list(self.word_extensions.difference(*valid))
        return blocked, deltas, invalid_extensions

    def __call__(self, input_ids, scores):
        for row, token_ids in enumerate(input_ids[:, self.prompt_length:].tolist()):
            history = b"".join(self.vocab.payloads.get(tid, b"") for tid in token_ids)
            served = tuple(bool(occurrence.search(history)) for _, occurrence, _ in self.snacks)
            tail = history[-self.tail_length:]
            blocked, changes, invalid_extensions = self._rules(tail, served)
            if changes:
                scores[row, list(changes)] += scores.new_tensor(list(changes.values()))
            if invalid_extensions:
                scores[row, invalid_extensions] -= 8.0
            if blocked:
                scores[row, list(blocked)] = -torch.inf
        return scores

class LimitBlankLines(LogitsProcessor):
    def __init__(self, vocab):
        self.blank_lines = [
            tid for tid, data in vocab.payloads.items() if re.search(rb"\n[ \t\r]*\n", data)
        ]
        self.ends_with_break = {
            tid for tid, data in vocab.payloads.items() if re.search(rb"[\r\n][ \t]*\Z", data)
        }
        self.after_break = [
            tid for tid, data in vocab.payloads.items()
            if data.isspace() or re.match(rb"[ \t]*[\r\n]", data)
        ]

    def __call__(self, input_ids, scores):
        scores[:, self.blank_lines] = -torch.inf
        for row, token_id in enumerate(input_ids[:, -1].tolist()):
            if token_id in self.ends_with_break:
                scores[row, self.after_break] = -torch.inf
        return scores

class StopAtSentenceEnd(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[:, self.prompt_length:]
        texts = self.tokenizer.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        finished = []
        for text in texts:
            boundaries = sum(
                end[1] != "." or not NONTERMINAL_DOT.search(text[:end.start()])
                for end in SENTENCE_END.finditer(text)
            )
            finished.append(boundaries >= 2)
        return torch.tensor(finished, dtype=torch.bool, device=input_ids.device)

def show_tokenization_example(tokenizer, vocab, word):
    canonical = tuple(tokenizer.encode(word, add_special_tokens=False))
    paths = list(vocab.tokenizations(word))
    character_ends = set(accumulate(len(char.encode("utf-8")) for char in word))
    whole_character_paths = [
        path for path in paths
        if all(end in character_ends for end in accumulate(len(vocab.payloads[tid]) for tid in path))
    ]
    with_space = sum(1 for _ in vocab.tokenizations(" " + word))
    print(f"\nАнализ токенизатора BPE для слова «{word}»")
    print(f"encode() возвращает один вариант: {canonical}")
    print(f"Всего без пробела: {len(paths)} разбиений, из них {len(whole_character_paths)} "
          "без деления букв.")
    print(f"С начальным пробелом: {with_space} разбиений.")
    alternative = min((path for path in whole_character_paths if path != canonical),
                      key=lambda path: (len(path), path), default=None)
    if alternative:
        pieces = " + ".join(vocab.payloads[tid].decode("utf-8") for tid in alternative)
        print(f"Другой вариант: {alternative} = {pieces}")

def keep_loading_log(record):
    if record.levelno != logging.WARNING:
        return True
    message = record.getMessage()
    if record.name == "huggingface_hub.utils._http":
        return "You are sending unauthenticated requests to the HF Hub." not in message

    plain = re.sub(r"\x1b\[[0-9;]*m", "", message)
    if not plain.startswith("GPT2LMHeadModel LOAD REPORT"):
        return True
    lines = plain.partition("\n\nNotes:")[0].splitlines()[1:]
    entries = []
    for line in lines:
        key, separator, rest = line.partition("|")
        if separator and key.strip() != "Key":
            entries.append((key.strip(), rest.partition("|")[0].strip()))
    return not entries or any(
        status != "UNEXPECTED"
        or not re.fullmatch(r"transformer\.h\.(?:\d+|\{[\d., ]+\})\.attn\.masked_bias", key)
        for key, status in entries
    )

@torch.inference_mode()
def generate(model, tokenizer, inputs, processors, temperature):
    torch.manual_seed(SEED)
    prompt_length = inputs["input_ids"].shape[1]
    output = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=temperature,
        top_k=40,
        logits_processor=processors,
        stopping_criteria=StoppingCriteriaList([StopAtSentenceEnd(tokenizer, prompt_length)]),
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)

def main():
    parser = argparse.ArgumentParser(description="Чилловый прогноз")
    parser.add_argument("--model", default=MODEL_ID, help="имя модели или путь к её локальной копии")
    parser.add_argument("--tokenizations", metavar="ТЕКСТ", help="вывести все токенизации текста")
    parser.add_argument("--temperature", type=float, default=0.75,
                        help="температура выборки в обоих прогнозах")
    args = parser.parse_args()
    if not 0 < args.temperature < float("inf"):
        parser.error("--temperature должна быть конечным положительным числом")

    transformers_logging.disable_progress_bar()
    for logger_name in ("huggingface_hub.utils._http", "transformers.modeling_utils"):
        logging.getLogger(logger_name).addFilter(keep_loading_log)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    vocab = ByteVocabulary(tokenizer)
    if args.tokenizations is not None:
        print(f"Точные токенизации для {args.tokenizations!r}")
        count = 0
        for count, path in enumerate(vocab.tokenizations(args.tokenizations), start=1):
            print(path)
        print(f"Всего: {count}")
        return

    model = AutoModelForCausalLM.from_pretrained(args.model).eval()
    inputs = tokenizer(PROMPT, return_tensors="pt")
    processor = SnackForecastProcessor(vocab, inputs["input_ids"].shape[1])
    line_limit = LimitBlankLines(vocab)

    ordinary = generate(model, tokenizer, inputs, LogitsProcessorList([line_limit]), args.temperature)
    controlled = generate(model, tokenizer, inputs,
                          LogitsProcessorList([processor, line_limit]), args.temperature)
    for title, continuation in (
        ("Без логит-процессора (обычный прогноз):", ordinary),
        ("С логит-процессором (чилловый прогноз):", controlled),
    ):
        forecast = " ".join((PROMPT + continuation).split())
        print(f"{title}\n{forecast}")

    words = re.findall(r"\w+", controlled)
    if words:
        snack_forms = {form for name, forms in SNACK_FORMS.items() for form in (name, *forms)}
        example = next((word for word in words if word.lower() in snack_forms), words[0])
        show_tokenization_example(tokenizer, vocab, example)
    count = sum(any(stem in word.lower() for stem in WEATHER_STEMS) for word in words)
    print(f"\nЗапрещенные основы в новом тексте: {count}")

if __name__ == "__main__":
    main()