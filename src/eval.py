import json
import os
import sys

# Добавляем текущую директорию в пути импорта
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from search import search as word_search, semantic_search, hybrid_search
    from elasticsearch import Elasticsearch
    import config
except ImportError as e:
    print(f"Ошибка импорта: {e}")
    sys.exit(1)

QA_FILE = "data/qa.jsonl" 
K = 3

def load_questions():
    if not os.path.exists(QA_FILE):
        print(f"Критическая ошибка: Файл {QA_FILE} не найден.")
        return []
    
    questions = []
    with open(QA_FILE, 'r', encoding='utf-8-sig') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            try:
                q = json.loads(line)
                # Проверка обязательных полей
                if not q.get("question") or not q.get("chunk_id"):
                    print(f"Критическая ошибка: В строке {line_num} пустой вопрос или chunk_id.")
                    return []
                questions.append(q)
            except json.JSONDecodeError:
                print(f"Критическая ошибка: Неверный JSON на строке {line_num}.")
                return []
    return questions

def check_index_ids(questions):
    """Проверяет, что все chunk_id из qa.jsonl существуют в базе."""
    print("Предварительная проверка эталонных ID в Elasticsearch...")
    try:
        es = Elasticsearch(config.ES_HOST)
        # Проверяем, что база вообще отвечает
        if not es.ping():
            raise ConnectionError("Elasticsearch недоступен.")
            
        missing_ids = []
        for q in questions:
            cid = q['chunk_id']
            res = es.search(index=config.ES_INDEX_NAME, body={"query": {"match": {"chunk_id": cid}}})
            if len(res["hits"]["hits"]) == 0:
                missing_ids.append((q['question'][:30], cid))
                
        if missing_ids:
            print(f"\n[КРИТИЧЕСКАЯ ОШИБКА] Найдено {len(missing_ids)} эталонных ID, которых нет в базе!")
            print("Вероятно, изменился алгоритм нарезки (CRLF/LF). Оценка остановлена.")
            for text, cid in missing_ids[:5]:
                print(f"  - Вопрос: '{text}...' -> Отсутствует ID: {cid}")
            if len(missing_ids) > 5:
                print("  ... и другие.")
            return False
        return True
    except Exception as e:
        print(f"[КРИТИЧЕСКАЯ ОШИБКА] Проблема с Elasticsearch: {e}")
        return False

def search_by_words(query: str, k: int) -> list[str]:
    try:
        return [res.chunk_id for res in word_search(query, top_k=k)]
    except Exception as e:
        raise RuntimeError(f"Сбой поиска по словам: {e}")

def search_by_semantic(query: str, k: int) -> list[str]:
    try:
        return [res.chunk_id for res in semantic_search(query, top_k=k)]
    except Exception as e:
        raise RuntimeError(f"Сбой семантического поиска: {e}")

def search_hybrid(query: str, k: int) -> list[str]:
    try:
        return [res.chunk_id for res in hybrid_search(query, top_k=k)]
    except Exception as e:
        raise RuntimeError(f"Сбой гибридного поиска: {e}")

def evaluate_method(search_func, questions: list[dict], k: int, method_name: str):
    print(f"\n--- Оценка метода: {method_name} ---")
    total_queries = 0
    sum_precision = 0.0
    sum_recall = 0.0
    hits_at_1 = 0
    
    for i, item in enumerate(questions, 1):
        query = item.get("question", "")
        correct_id = item.get("chunk_id", "")
        
        total_queries += 1
        try:
            found_ids = search_func(query, k)
        except RuntimeError as e:
            print(f"\n[КРИТИЧЕСКАЯ ОШИБКА] Оценка прервана!")
            print(f"Причина: {e}")
            print("Таблица метрик НЕ будет сохранена.")
            sys.exit(1)
        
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
    if not questions:
        print("Оценка остановлена из-за ошибок в qa.jsonl.")
        return
        
    print(f"Загружено вопросов: {len(questions)}")
    
    # Проверяем ID перед оценкой
    if not check_index_ids(questions):
        print("\nОценка НЕ выполнена. Файл report/eval_metrics.md не изменен.")
        return
    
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
            
    with open("report/eval_metrics.md", "w", encoding="utf-8") as f:
        f.write("### Результаты eval.py (Лиза К)\n")
        f.write("| Метод | Hit@1 | Precision@3 | Recall@3 |\n")
        f.write("|---|---|---|---|\n")
        for r in results_table:
            f.write(f"| {r['method']} | {r['hit1']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} |\n")
    print("\nТаблица успешно сохранена в файл report/eval_metrics.md!")

if __name__ == "__main__":
    main()