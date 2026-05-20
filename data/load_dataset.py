from datasets import load_dataset
import pandas as pd
import re
import json  # ← ДОБАВИТЬ ЭТУ СТРОКУ

HF_TOKEN = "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"

def clean_text(text):
    """Очистка текста"""
    if not text:
        return ""
    text = str(text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_qa_from_messages(messages_list):
    """Извлечение QA пар из messages формата"""
    qa_pairs = []
    
    for i, message in enumerate(messages_list):
        # Ищем user question
        if message.get('role') == 'user':
            question = clean_text(message.get('content', ''))
            
            # Ищем следующий assistant ответ
            if i + 1 < len(messages_list) and messages_list[i + 1].get('role') == 'assistant':
                answer = clean_text(messages_list[i + 1].get('content', ''))
                
                if question and answer and len(question) > 5 and len(answer) > 5:
                    # Определяем язык (по наличию казахских букв)
                    has_kazakh = bool(re.search(r'[құғһәіңөүҚҰҒҺӘІҢӨҮ]', question))
                    language = "kazakh" if has_kazakh else "russian"
                    
                    qa_pairs.append({
                        "instruction": question,
                        "output": answer,
                        "language": language
                    })
    
    return qa_pairs

def load_and_prepare_data():
    """Загрузка датасета в формате messages"""
    print("Загрузка датасета TSaltanat/kazakh-history-7synyp...")
    ds = load_dataset("TSaltanat/kazakh-history-7synyp", token=HF_TOKEN)
    
    print(f"Доступные сплиты: {list(ds.keys())}")
    print(f"Структура train: {ds['train'].column_names}")
    print(f"Размер train: {len(ds['train'])}")
    print(f"Размер test: {len(ds['test'])}")
    
    all_qa_pairs = []
    
    # Обрабатываем train сплит
    print("\nОбработка train сплита...")
    for idx, item in enumerate(ds['train']):
        if 'messages' in item:
            qa_pairs = extract_qa_from_messages(item['messages'])
            all_qa_pairs.extend(qa_pairs)
        
        # Прогресс
        if (idx + 1) % 50 == 0:
            print(f"Обработано {idx + 1} записей...")
    
    # Обрабатываем test сплит
    print("\nОбработка test сплита...")
    for idx, item in enumerate(ds['test']):
        if 'messages' in item:
            qa_pairs = extract_qa_from_messages(item['messages'])
            all_qa_pairs.extend(qa_pairs)
    
    print(f"\n✅ Загружено {len(all_qa_pairs)} QA-пар")
    
    # Статистика по языкам
    if all_qa_pairs:
        kazakh_count = sum(1 for qa in all_qa_pairs if qa['language'] == 'kazakh')
        russian_count = sum(1 for qa in all_qa_pairs if qa['language'] == 'russian')
        
        print(f"Казахские: {kazakh_count}")
        print(f"Русские: {russian_count}")
        
        print("\nПример QA-пары:")
        print(f"Вопрос: {all_qa_pairs[0]['instruction'][:150]}...")
        print(f"Ответ: {all_qa_pairs[0]['output'][:150]}...")
        print(f"Язык: {all_qa_pairs[0]['language']}")
    
    return all_qa_pairs

def inspect_first_items():
    """Детальный просмотр первых элементов датасета"""
    print("="*60)
    print("ДЕТАЛЬНЫЙ ПРОСМОТР ПЕРВЫХ ЗАПИСЕЙ")
    print("="*60)
    
    ds = load_dataset("TSaltanat/kazakh-history-7synyp", token=HF_TOKEN)
    
    # Просматриваем первые 3 записи из train
    for i in range(min(3, len(ds['train']))):
        print(f"\n{'='*40}")
        print(f"Запись {i+1}:")
        print(f"{'='*40}")
        
        messages = ds['train'][i]['messages']
        for j, msg in enumerate(messages):
            print(f"\nСообщение {j+1}:")
            print(f"  Role: {msg['role']}")
            print(f"  Content: {msg['content'][:200]}...")
    
    return ds

if __name__ == "__main__":
    # Сначала посмотрим структуру
    inspect_first_items()
    
    print("\n" + "="*60)
    print("ЗАГРУЗКА QA ПАР")
    print("="*60)
    
    # Загружаем все QA пары
    qa_pairs = load_and_prepare_data()
    
    if qa_pairs:
        # Сохраняем в CSV для дальнейшего использования
        df = pd.DataFrame(qa_pairs)
        df.to_csv('kazakh_history_qa_dataset.csv', index=False)
        print(f"\n✅ Данные сохранены в 'kazakh_history_qa_dataset.csv'")
        
        # Показываем статистику
        print("\n📊 СТАТИСТИКА ДАТАСЕТА:")
        print(f"Всего пар: {len(df)}")
        print(f"Уникальных вопросов: {df['instruction'].nunique()}")
        print(f"Средняя длина вопроса: {df['instruction'].str.len().mean():.0f} символов")
        print(f"Средняя длина ответа: {df['output'].str.len().mean():.0f} символов")
        
        # Сохраняем в формате JSONL для fine-tuning
        with open('kazakh_history_qa.jsonl', 'w', encoding='utf-8') as f:
            for qa in qa_pairs:
                json_line = {
                    "instruction": qa["instruction"],
                    "output": qa["output"],
                    "language": qa["language"]
                }
                f.write(json.dumps(json_line, ensure_ascii=False) + '\n')
        
        print("✅ Данные сохранены в 'kazakh_history_qa.jsonl'")
        
        # Показываем распределение по языкам
        print("\n📊 РАСПРЕДЕЛЕНИЕ ПО ЯЗЫКАМ:")
        lang_dist = df['language'].value_counts()
        for lang, count in lang_dist.items():
            print(f"  {lang}: {count} ({count/len(df)*100:.1f}%)")
    else:
        print("❌ Не удалось извлечь QA пары")