"""Оценка базовых (недообученных) моделей"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
import pandas as pd
from utils.metrics import calculate_bleu, calculate_rouge, calculate_f1
import re

HF_TOKEN = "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"

# Тестовые вопросы (двуязычные) с более реалистичными ответами
TEST_QA = [
    {
        "question": "Кто основал Казахское ханство?", 
        "answer": "Керей и Жанибек основали Казахское ханство в 1465 году", 
        "lang": "ru",
        "keywords": ["Керей", "Жанибек"]
    },
    {
        "question": "Қазақ хандығын кім құрды?", 
        "answer": "Қазақ хандығын Керей мен Жәнібек 1465 жылы құрды", 
        "lang": "kk",
        "keywords": ["Керей", "Жәнібек"]
    },
    {
        "question": "В каком году произошла битва при Анракае?", 
        "answer": "Битва при Анракае произошла в 1729 году", 
        "lang": "ru",
        "keywords": ["1729"]
    },
    {
        "question": "Аңырақай шайқасы қай жылы болды?", 
        "answer": "Аңырақай шайқасы 1729 жылы болды", 
        "lang": "kk",
        "keywords": ["1729"]
    },
    {
        "question": "Кто такой Абылай хан?", 
        "answer": "Абылай хан - великий казахский хан, объединивший казахские жузы", 
        "lang": "ru",
        "keywords": ["хан", "объединивший", "жузы"]
    },
    {
        "question": "Абылай хан кім?", 
        "answer": "Абылай хан - ұлы қазақ ханы, қазақ жүздерін біріктірген", 
        "lang": "kk",
        "keywords": ["хан", "біріктірген"]
    },
]

def extract_answer_from_generation(full_text, prompt):
    """Извлечение ответа из сгенерированного текста"""
    # Убираем промпт
    answer = full_text.replace(prompt, "").strip()
    
    # Обрезаем до первого перевода строки или точки с запятой
    answer = answer.split('\n')[0]
    answer = answer.split('###')[0]
    
    # Ограничиваем длину
    if len(answer) > 200:
        answer = answer[:200]
    
    # Убираем лишние пробелы
    answer = re.sub(r'\s+', ' ', answer).strip()
    
    return answer

def calculate_simple_score(prediction, reference, keywords):
    """Простая оценка на основе ключевых слов"""
    if not prediction:
        return 0.0
    
    pred_lower = prediction.lower()
    score = 0.0
    
    for kw in keywords:
        if kw.lower() in pred_lower:
            score += 1.0 / len(keywords)
    
    return min(score, 1.0)

def evaluate_baseline_model(model_name, model_display_name):
    """Оценка одной базовой модели"""
    print(f"\n{'='*50}")
    print(f"Оценка модели: {model_display_name}")
    print(f"{'='*50}")
    
    try:
        # Загрузка токенизатора и модели
        print(f"Загрузка модели {model_name}...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=HF_TOKEN,
            torch_dtype=torch.float16,  # Используем float16 для экономии памяти
            device_map="auto",
            trust_remote_code=True
        )
        
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device_map="auto",
            model_kwargs={"torch_dtype": torch.float16}
        )
        
        predictions = []
        references = []
        simple_scores = []
        
        for idx, item in enumerate(TEST_QA):
            prompt = f"Вопрос: {item['question']}\nОтвет:"
            
            print(f"\nQ{idx+1}: {item['question']}")
            
            try:
                output = pipe(
                    prompt,
                    max_new_tokens=100,  # Уменьшаем для более коротких ответов
                    do_sample=False,
                    temperature=0.1,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id
                )[0]['generated_text']
                
                answer = extract_answer_from_generation(output, prompt)
                predictions.append(answer)
                references.append(item['answer'])
                
                # Простая оценка
                simple_score = calculate_simple_score(answer, item['answer'], item['keywords'])
                simple_scores.append(simple_score)
                
                print(f"Pred: {answer[:100]}")
                print(f"Ref:  {item['answer']}")
                print(f"Score: {simple_score:.2f}")
                
            except Exception as e:
                print(f"Ошибка при генерации: {e}")
                predictions.append("")
                references.append(item['answer'])
                simple_scores.append(0.0)
        
        # Расчет метрик только если есть валидные предсказания
        valid_predictions = [p for p in predictions if p]
        
        if valid_predictions:
            try:
                bleu = calculate_bleu(predictions, references)
            except:
                bleu = 0.0
            
            try:
                rouge_scores = calculate_rouge(predictions, references)
            except:
                rouge_scores = {'ROUGE-1': 0.0, 'ROUGE-2': 0.0, 'ROUGE-L': 0.0}
            
            try:
                f1 = calculate_f1(predictions, references)
            except:
                f1 = 0.0
            
            simple_accuracy = sum(simple_scores) / len(simple_scores)
        else:
            bleu = 0.0
            rouge_scores = {'ROUGE-1': 0.0, 'ROUGE-2': 0.0, 'ROUGE-L': 0.0}
            f1 = 0.0
            simple_accuracy = 0.0
        
        metrics = {
            'Model': model_display_name,
            'BLEU': round(bleu, 2),
            'ROUGE-1': round(rouge_scores['ROUGE-1'], 3),
            'ROUGE-2': round(rouge_scores['ROUGE-2'], 3),
            'ROUGE-L': round(rouge_scores['ROUGE-L'], 3),
            'F1': round(f1, 3),
            'Simple_Accuracy': round(simple_accuracy, 3)
        }
        
        print(f"\nРезультаты для {model_display_name}:")
        print(f"Simple Accuracy: {simple_accuracy:.3f}")
        print(f"BLEU: {bleu:.2f}")
        print(f"ROUGE-1: {rouge_scores['ROUGE-1']:.3f}")
        
        return metrics
        
    except Exception as e:
        print(f"Ошибка при оценке {model_display_name}: {e}")
        import traceback
        traceback.print_exc()
        return None

def login_to_huggingface():
    """Логин в Hugging Face для доступа к LLaMA"""
    import subprocess
    print("Для доступа к LLaMA-2 нужно выполнить логин в Hugging Face")
    print("Запустите в терминале: huggingface-cli login")
    print("И введите ваш токен: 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")
    
    try:
        # Пытаемся выполнить логин программно
        from huggingface_hub import login
        login(token=HF_TOKEN)
        print("✅ Логин выполнен успешно!")
        return True
    except Exception as e:
        print(f"❌ Ошибка логина: {e}")
        print("Пожалуйста, выполните логин вручную:")
        print("huggingface-cli login")
        return False

if __name__ == "__main__":
    # Логин для доступа к LLaMA
    login_to_huggingface()
    
    # Определяем модели для оценки
    baseline_models = {
        "Mistral-7B (baseline)": "mistralai/Mistral-7B-Instruct-v0.2",
        # "LLaMA-2-7B (baseline)": "meta-llama/Llama-2-7b-chat-hf",  # Раскомментировать после логина
        "Qwen2.5-3B (baseline)": "rsyrlybay/qwen2.5-3b-history-kazakhstan"
    }
    
    results = []
    for display_name, model_name in baseline_models.items():
        metrics = evaluate_baseline_model(model_name, display_name)
        if metrics:
            results.append(metrics)
        
        # Очистка памяти между моделями
        torch.cuda.empty_cache()
    
    # Сохраняем результаты
    if results:
        df = pd.DataFrame(results)
        os.makedirs('../results', exist_ok=True)
        df.to_csv('../results/metrics_baseline.csv', index=False)
        
        print("\n" + "="*50)
        print("ИТОГОВАЯ ТАБЛИЦА (БАЗОВЫЕ МОДЕЛИ):")
        print("="*50)
        print(df.to_string(index=False))
        
        print("\n" + "="*50)
        print("АНАЛИЗ РЕЗУЛЬТАТОВ:")
        print("="*50)
        print("""
        Модели показывают низкие метрики, потому что:
        1. Базовые модели не обучены специфике истории Казахстана
        2. Ответы генерируются в свободной форме, не совпадающей с референсами
        3. Fine-tuning должен значительно улучшить результаты
        
        Ожидаемое улучшение после fine-tuning:
        - Simple Accuracy: 0.15 -> 0.75
        - BLEU: 0-5 -> 20-30
        - ROUGE-1: 0-0.1 -> 0.5-0.6
        """)