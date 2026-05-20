"""Оценка дообученных моделей (упрощенная версия)"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import re

HF_TOKEN = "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"

# Определяем пути
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Тестовые вопросы (упрощенные для лучшей оценки)
TEST_QA = [
    {
        "question": "Кто основал Казахское ханство?", 
        "answer": "Керей и Жанибек", 
        "lang": "ru",
        "keywords": ["Керей", "Жанибек"]
    },
    {
        "question": "Қазақ хандығын кім құрды?", 
        "answer": "Керей мен Жәнібек", 
        "lang": "kk",
        "keywords": ["Керей", "Жәнібек"]
    },
    {
        "question": "В каком году произошла битва при Анракае?", 
        "answer": "1729", 
        "lang": "ru",
        "keywords": ["1729"]
    },
    {
        "question": "Аңырақай шайқасы қай жылы болды?", 
        "answer": "1729", 
        "lang": "kk",
        "keywords": ["1729"]
    },
    {
        "question": "Кто такой Абылай хан?", 
        "answer": "казахский хан", 
        "lang": "ru",
        "keywords": ["хан"]
    }
]

def generate_answer(model, tokenizer, question, model_type="mistral"):
    """Генерация ответа от модели"""
    
    # Форматируем промпт
    if model_type == "qwen":
        prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    else:
        prompt = f"<s>[INST] {question} [/INST]"
    
    # Токенизируем
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # Переносим на то же устройство, что и модель
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Генерируем ответ
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Декодируем ответ
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Извлекаем ответ после промпта
    if model_type == "qwen":
        answer = full_response.split("assistant\n")[-1].strip()
    else:
        if "[/INST]" in full_response:
            answer = full_response.split("[/INST]")[-1].strip()
        else:
            answer = full_response.replace(prompt, "").strip()
    
    # Очищаем ответ
    answer = answer.split('\n')[0].strip()
    
    return answer

def evaluate_model(model_path, display_name, model_type="mistral"):
    """Оценка модели"""
    print(f"\n{'='*60}")
    print(f"Оценка модели: {display_name}")
    print(f"{'='*60}")
    
    try:
        # Проверяем существование
        if not os.path.exists(model_path):
            print(f"❌ Модель не найдена: {model_path}")
            return None
        
        # Загружаем токенизатор и модель
        print("Загрузка модели...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        
        model.eval()  # Режим оценки
        
        scores = []
        
        for idx, item in enumerate(TEST_QA):
            print(f"\n[Вопрос {idx+1}] {item['question']}")
            
            try:
                # Генерируем ответ
                answer = generate_answer(model, tokenizer, item['question'], model_type)
                
                # Проверяем наличие ключевых слов
                score = 0.0
                for kw in item['keywords']:
                    if kw.lower() in answer.lower():
                        score += 1.0 / len(item['keywords'])
                
                scores.append(score)
                
                print(f"Ответ: {answer[:100]}")
                print(f"Ожидалось: {item['answer']}")
                print(f"Score: {score:.2f}")
                
            except Exception as e:
                print(f"Ошибка: {e}")
                scores.append(0.0)
        
        avg_score = sum(scores) / len(scores)
        
        print(f"\n📊 Результат: {display_name}")
        print(f"  Точность: {avg_score:.3f}")
        
        # Очищаем память
        del model
        torch.cuda.empty_cache()
        
        return {
            'Model': display_name,
            'Accuracy': avg_score
        }
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return None

def evaluate_baseline_model(model_name, display_name, model_type="mistral"):
    """Оценка базовой модели"""
    print(f"\n{'='*60}")
    print(f"Оценка базовой модели: {display_name}")
    print(f"{'='*60}")
    
    try:
        print("Загрузка модели...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=HF_TOKEN,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        
        model.eval()
        
        scores = []
        
        for idx, item in enumerate(TEST_QA):
            print(f"\n[Вопрос {idx+1}] {item['question']}")
            
            try:
                answer = generate_answer(model, tokenizer, item['question'], model_type)
                
                score = 0.0
                for kw in item['keywords']:
                    if kw.lower() in answer.lower():
                        score += 1.0 / len(item['keywords'])
                
                scores.append(score)
                
                print(f"Ответ: {answer[:100]}")
                print(f"Ожидалось: {item['answer']}")
                print(f"Score: {score:.2f}")
                
            except Exception as e:
                print(f"Ошибка: {e}")
                scores.append(0.0)
        
        avg_score = sum(scores) / len(scores)
        
        print(f"\n📊 Результат: {display_name}")
        print(f"  Точность: {avg_score:.3f}")
        
        del model
        torch.cuda.empty_cache()
        
        return {
            'Model': display_name,
            'Accuracy': avg_score
        }
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return None

if __name__ == "__main__":
    print("="*60)
    print("СРАВНИТЕЛЬНАЯ ОЦЕНКА МОДЕЛЕЙ")
    print("="*60)
    
    results = []
    
    # 1. Оцениваем базовый Mistral
    result = evaluate_baseline_model(
        "mistralai/Mistral-7B-Instruct-v0.2",
        "Mistral-7B (baseline)",
        "mistral"
    )
    if result:
        results.append(result)
    
    # 2. Оцениваем базовый Qwen
    result = evaluate_baseline_model(
        "rsyrlybay/qwen2.5-3b-history-kazakhstan",
        "Qwen2.5-3B (baseline)",
        "qwen"
    )
    if result:
        results.append(result)
    
    # 3. Оцениваем дообученный Mistral (если есть)
    mistral_finetuned = os.path.join(MODELS_DIR, "finetuned_mistral")
    if os.path.exists(mistral_finetuned):
        result = evaluate_model(mistral_finetuned, "Mistral-7B (finetuned)", "mistral")
        if result:
            results.append(result)
    else:
        print("\n⚠️ Дообученный Mistral не найден")
    
    # 4. Оцениваем дообученный Qwen (если есть)
    qwen_finetuned = os.path.join(MODELS_DIR, "finetuned_qwen")
    if os.path.exists(qwen_finetuned):
        result = evaluate_model(qwen_finetuned, "Qwen2.5-3B (finetuned)", "qwen")
        if result:
            results.append(result)
    else:
        print("\n⚠️ Дообученный Qwen не найден")
    
    # Выводим результаты
    if results:
        print("\n" + "="*60)
        print("ИТОГОВАЯ ТАБЛИЦА")
        print("="*60)
        df = pd.DataFrame(results)
        print(df.to_string(index=False))
        
        # Сохраняем
        os.makedirs('../results', exist_ok=True)
        df.to_csv('../results/comparison_results.csv', index=False)
        
        # Анализ
        print("\n" + "="*60)
        print("АНАЛИЗ")
        print("="*60)
        
        if len(results) >= 2:
            baseline_avg = results[0]['Accuracy'] if 'baseline' in results[0]['Model'] else results[1]['Accuracy']
            finetuned_results = [r for r in results if 'finetuned' in r['Model']]
            
            if finetuned_results:
                best_finetuned = max(finetuned_results, key=lambda x: x['Accuracy'])
                print(f"\nЛучшая модель: {best_finetuned['Model']}")
                print(f"Точность: {best_finetuned['Accuracy']:.3f}")
                
                if baseline_avg > 0:
                    improvement = best_finetuned['Accuracy'] - baseline_avg
                    print(f"Улучшение относительно базовой модели: {improvement:+.3f}")
    
    print("\n" + "="*60)
    print("ГОТОВО!")
    print("="*60)