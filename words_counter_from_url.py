import re
import requests
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup


def fetch_text(url: str) -> str:
    response = requests.get(url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')
    return soup.get_text(separator=' ')


def tokenize(text: str) -> list[str]:
    words = re.findall(r'\b\w+\b', text.lower())
    return words


def map_function(chunk: list[str]) -> dict:
    local_counter = Counter(chunk)
    return local_counter


def reduce_function(mapped_results: list[Counter]) -> Counter:
    final_counter = Counter()
    for partial in mapped_results:
        final_counter.update(partial)
    return final_counter


def map_reduce(words: list[str], num_workers: int = 4) -> Counter:
    chunk_size = len(words) // num_workers
    chunks = [words[i:i + chunk_size] for i in range(0, len(words), chunk_size)]

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        mapped = list(executor.map(map_function, chunks))

    reduced = reduce_function(mapped)
    return reduced


def visualize_top_words(word_counts: Counter, top_n: int = 10) -> None:
    most_common = word_counts.most_common(top_n)
    words, counts = zip(*most_common)

    plt.figure(figsize=(10, 5))
    plt.bar(words, counts)
    plt.xlabel("Слова")
    plt.ylabel("Кількість вживань")
    plt.title(f"Топ-{top_n} найчастіше вживаних слів")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 🔗 Заміни на будь-який потрібний URL
    url = "https://itc.ua/ua/articles/test-drajv-renault-kardian-mozhlyvo-vse/"  

    try:
        print("📥 Завантаження тексту...")
        text = fetch_text(url)

        print("🔍 Токенізація...")
        words = tokenize(text)

        print("🧮 Аналіз частоти слів (MapReduce)...")
        word_counts = map_reduce(words, num_workers=8)

        print("📊 Візуалізація результатів...")
        visualize_top_words(word_counts, top_n=10)

    except Exception as e:
        print(f"❌ Помилка: {e}")
