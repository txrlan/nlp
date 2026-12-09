from pathlib import Path

import gensim

MODEL_PATH = Path(__file__).with_name("cbow.txt")
POSITIVE = ["устройство_NOUN", "гиацинт_NOUN"]
NEGATIVE = ["беспорядок_NOUN"]
TARGETS = {"система_NOUN", "тюльпан_NOUN"}

def nearest_nouns(model, positive, negative, count=10):
    topn = min(2 * count, len(model))
    while True:
        neighbors = model.most_similar(positive=positive, negative=negative, topn=topn)
        nouns = [(word, score) for word, score in neighbors if word.endswith("_NOUN")]
        if len(nouns) >= count or topn == len(model):
            return nouns[:count]

        topn = min(2 * topn, len(model))

def main():
    print("Загрузка предобученных векторов Word2Vec…", flush=True)
    model = gensim.models.KeyedVectors.load_word2vec_format(MODEL_PATH, binary=False)
    nearest = nearest_nouns(model, POSITIVE, NEGATIVE)

    expression = " + ".join(word.removesuffix("_NOUN") for word in POSITIVE)
    for word in NEGATIVE:
        expression += f" − {word.removesuffix('_NOUN')}"
    print(f"\nВыражение: {expression}")
    print("Десять ближайших существительных по косинусному сходству:")
    for rank, (word, similarity) in enumerate(nearest, start=1):
        lemma = word.removesuffix("_NOUN")
        marker = "  <- целевое слово" if word in TARGETS else ""
        print(f"{rank:2d}. {lemma:18s} {similarity:.6f}{marker}")

if __name__ == "__main__":
    main()
