import json
import os
import sys

# Добавляем текущую директорию в пути импорта
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Импортируем функции поиска
try:
    from search import search as word_search, semantic_search, hybrid_search
except ImportError as e:
    print(f"Ошибка импорта из search.py: {e}")

QA_FILE = "data/qa.jsonl" 
K = 3

def load_questions():
    if not os.path.exists(QA_FILE):
        print(f"Ошибка: Не могу найти файл {QA_FILE}")
        return []
    questions = []
    with open(QA_FILE, 'r', encoding='utf-8-sig') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Ошибка JSON на строке {line_num}.")
    return questions

# --- ОБЕРТКИ ДЛЯ ФУНКЦИЙ ПОИСКА ---
def search_by_words(query: str, k: int) -> list[str]:
    try:
        return [res.chunk_id for res in word_search(query, top_k=k)]
    except Exception as e:
        # Пробрасываем ошибку выше, чтобы программа поняла, что это сбой
        raise RuntimeError(f"Техническая ошибка в поиске по словам: {e}")

def search_by_semantic(query: str, k: int) -> list[str]:
    try:
        return [res.chunk_id for res in semantic_search(query, top_k=k)]
    except Exception as e:
        raise RuntimeError(f"Техническая ошибка в семантическом поиске: {e}")

def search_hybrid(query: str, k: int) -> list[str]:
    try:
        return [res.chunk_id for res in hybrid_search(query, top_k=k)]
    except Exception as e:
        raise RuntimeError(f"Техническая ошибка в гибридном поиске: {e}")

# --- ПОДСЧЕТ МЕТРИК ---
def evaluate_method(search_func, questions: list[dict], k: int, method_name: str):
    print(f"\n--- Оценка метода: {method_name} ---")
    
    total_queries = 0
    sum_precision = 0.0
    sum_recall = 0.0
    hits_at_1 = 0
    
    for i, item in enumerate(questions, 1):
        query = item.get("question", "")
        correct_id = item.get("chunk_id", "")
        
        if not correct_id:
            continue
            
        total_queries += 1
        try:
            found_ids = search_func(query, k)
        except RuntimeError as e:
            print(f"\n[КРИТИЧЕСКАЯ ОШИБКА] Оценка прервана!")
            print(f"Причина: {e}")
            print("Таблица метрик НЕ будет сохранена, чтобы не записывать ложные данные.")
            sys.exit(1) # Останавливаем программу
        
        # Подсчет Hit@1
        if len(found_ids) > 0 and found_ids[0] == correct_id:
            hits_at_1 += 1

        if correct_id in found_ids:
            precision = 1.0 / k
            recall = 1.0
            status = "Попадание"
        else:
            precision = 0.0
            recall = 0.0
            status = "Промах"
            
        sum_precision += precision
        sum_recall += recall
        print(f"[{i}] {status} | Вопрос: {query[:50]}...")
            
    if total_queries == 0:
        return None
        
    avg_precision = sum_precision / total_queries
    avg_recall = sum_recall / total_queries
    hit1_rate = hits_at_1 / total_queries
    
    print(f"Результат: Hit@1 = {hit1_rate:.4f} | Precision@{k} = {avg_precision:.4f} | Recall@{k} = {avg_recall:.4f}")
    
    return {"method": method_name, "hit1": hit1_rate, "precision": avg_precision, "recall": avg_recall}

def main():
    print("Запуск оценки качества поиска (eval.py)")
    questions = load_questions()
    print(f"Загружено вопросов: {len(questions)}")
    
    methods = [
        ("Поиск по словам", search_by_words),
        ("Поиск по смыслу", search_by_semantic),
        ("Гибридный поиск", search_hybrid)
    ]
    
    results_table = []
    for method_name, search_func in methods:
        res = evaluate_method(search_func, questions, K, method_name)
        if res:
            results_table.append(res)
            
    # Сохранение честной таблицы в отдельный файл (чтобы не ломать общий отчет)
    with open("report/eval_metrics.md", "w", encoding="utf-8") as f:
        f.write("### Результаты eval.py (Лиза К)\n")
        f.write("| Метод | Hit@1 | Precision@3 | Recall@3 |\n")
        f.write("|---|---|---|---|\n")
        for r in results_table:
            f.write(f"| {r['method']} | {r['hit1']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} |\n")
    print("\nТаблица успешно сохранена в файл report/eval_metrics.md!")

if __name__ == "__main__":
    main()