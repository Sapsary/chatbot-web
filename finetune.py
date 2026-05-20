"""Fine-tuning моделей с использованием LoRA/QLoRA для GPU"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    default_data_collator
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import pandas as pd
import json

HF_TOKEN = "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"

# Определяем пути
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def check_gpu():
    """Проверка GPU перед началом"""
    print("\n" + "="*60)
    print("ПРОВЕРКА GPU")
    print("="*60)
    
    if torch.cuda.is_available():
        print(f"✅ GPU найден: {torch.cuda.get_device_name(0)}")
        print(f"   Видеопамять: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"   CUDA версия: {torch.version.cuda}")
        
        # Очищаем кэш
        torch.cuda.empty_cache()
        return True
    else:
        print("❌ GPU не найден!")
        return False

def format_conversation(instruction, output):
    """Форматирование диалога для обучения"""
    return f"<s>[INST] {instruction} [/INST] {output} </s>"

def format_qwen_conversation(instruction, output):
    """Форматирование для Qwen модели"""
    return f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"

def load_training_data(model_type="mistral"):
    """Загрузка подготовленных QA пар"""
    csv_path = os.path.join(DATA_DIR, 'kazakh_history_qa_dataset.csv')
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"✅ Загружено {len(df)} записей из CSV")
    else:
        raise FileNotFoundError(f"Файлы данных не найдены в {DATA_DIR}")
    
    # Форматируем текст для обучения в зависимости от модели
    if model_type == "qwen":
        df['text'] = df.apply(lambda x: format_qwen_conversation(x['instruction'], x['output']), axis=1)
    else:
        df['text'] = df.apply(lambda x: format_conversation(x['instruction'], x['output']), axis=1)
    
    print(f"\n📝 Пример форматированного текста:")
    print(df['text'].iloc[0][:200])
    
    return df

def tokenize_function(tokenizer, examples):
    """Токенизация с созданием labels"""
    # Токенизируем тексты
    tokenized = tokenizer(
        examples['text'],
        truncation=True,
        padding='max_length',
        max_length=512,
        return_tensors=None
    )
    
    # Создаем labels (копируем input_ids)
    tokenized['labels'] = tokenized['input_ids'].copy()
    
    return tokenized

def finetune_mistral(output_dir):
    """Дообучение Mistral модели"""
    
    print(f"\n{'='*60}")
    print(f"Дообучение модели: Mistral-7B")
    print(f"{'='*60}")
    
    model_name = "mistralai/Mistral-7B-Instruct-v0.2"
    
    # Загрузка данных
    df = load_training_data(model_type="mistral")
    dataset = Dataset.from_pandas(df[['text']])
    
    # Разделение на train/val
    train_test_split = dataset.train_test_split(test_size=0.15, seed=42)
    train_dataset = train_test_split['train']
    val_dataset = train_test_split['test']
    
    print(f"\n📊 Данные:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val: {len(val_dataset)}")
    
    # Конфигурация QLoRA (4-bit)
    print("\n🔧 Настройка QLoRA (4-bit quantization)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    
    # Загрузка токенизатора
    print(f"\n📥 Загрузка токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN, trust_remote_code=True)
    
    # Настройка токенизатора
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Токенизация с созданием labels
    print("🔄 Токенизация...")
    
    def tokenize_wrapper(examples):
        return tokenize_function(tokenizer, examples)
    
    train_dataset = train_dataset.map(tokenize_wrapper, batched=True, remove_columns=['text'])
    val_dataset = val_dataset.map(tokenize_wrapper, batched=True, remove_columns=['text'])
    
    # Загрузка модели
    print(f"\n📥 Загрузка модели {model_name}...")
    print("⏳ Это может занять 5-10 минут...")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=HF_TOKEN,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
    
    # Подготовка для QLoRA
    model = prepare_model_for_kbit_training(model)
    
    # LoRA конфигурация для Mistral
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    
    print("\n📊 Trainable parameters:")
    model.print_trainable_parameters()
    
    # Включаем gradient checkpointing
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    
    # Создаем директорию
    os.makedirs(output_dir, exist_ok=True)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        fp16=False,
        bf16=True,
        learning_rate=2e-4,
        save_total_limit=2,
        gradient_checkpointing=True,
        remove_unused_columns=False
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator
    )
    
    # Запуск обучения
    print("\n🚀 Начало обучения на GPU...")
    print("⏳ Время обучения: ~30-60 минут")
    
    trainer.train()
    
    # Сохранение
    print("\n💾 Сохранение модели...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n✅ Mistral модель сохранена в {output_dir}")
    
    # Информация о памяти
    if torch.cuda.is_available():
        print(f"\n📊 Использование GPU памяти:")
        print(f"   Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
        print(f"   Cached: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")
    
    return True

def finetune_qwen(output_dir):
    """Дообучение Qwen модели"""
    
    print(f"\n{'='*60}")
    print(f"Дообучение модели: Qwen2.5-3B-History")
    print(f"{'='*60}")
    
    model_name = "rsyrlybay/qwen2.5-3b-history-kazakhstan"
    
    # Загрузка данных с форматированием для Qwen
    df = load_training_data(model_type="qwen")
    dataset = Dataset.from_pandas(df[['text']])
    
    # Разделение на train/val
    train_test_split = dataset.train_test_split(test_size=0.15, seed=42)
    train_dataset = train_test_split['train']
    val_dataset = train_test_split['test']
    
    print(f"\n📊 Данные:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val: {len(val_dataset)}")
    
    # Конфигурация QLoRA (4-bit)
    print("\n🔧 Настройка QLoRA (4-bit quantization)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    
    # Загрузка токенизатора
    print(f"\n📥 Загрузка токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN, trust_remote_code=True)
    
    # Настройка токенизатора для Qwen
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Токенизация
    print("🔄 Токенизация...")
    
    def tokenize_wrapper(examples):
        return tokenize_function(tokenizer, examples)
    
    train_dataset = train_dataset.map(tokenize_wrapper, batched=True, remove_columns=['text'])
    val_dataset = val_dataset.map(tokenize_wrapper, batched=True, remove_columns=['text'])
    
    # Загрузка модели
    print(f"\n📥 Загрузка модели {model_name}...")
    print("⏳ Это может занять 5-10 минут...")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=HF_TOKEN,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
    
    # Подготовка для QLoRA
    model = prepare_model_for_kbit_training(model)
    
    # LoRA конфигурация для Qwen (меньше параметров)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    
    print("\n📊 Trainable parameters:")
    model.print_trainable_parameters()
    
    # Включаем gradient checkpointing
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    
    # Создаем директорию
    os.makedirs(output_dir, exist_ok=True)
    
    # Training arguments для Qwen (можно больше batch size)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,  # Больше, так как модель меньше
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        fp16=False,
        bf16=True,
        learning_rate=2e-4,
        save_total_limit=2,
        gradient_checkpointing=True,
        remove_unused_columns=False
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator
    )
    
    # Запуск обучения
    print("\n🚀 Начало обучения на GPU...")
    print("⏳ Время обучения: ~20-30 минут (модель меньше)")
    
    trainer.train()
    
    # Сохранение
    print("\n💾 Сохранение модели...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n✅ Qwen модель сохранена в {output_dir}")
    
    return True

if __name__ == "__main__":
    print("="*60)
    print("FINE-TUNING НА GPU")
    print("="*60)
    
    # Проверяем GPU
    if not check_gpu():
        print("\n❌ GPU не найден. Fine-tuning невозможен.")
        sys.exit(1)
    
    # Проверяем данные
    csv_path = os.path.join(DATA_DIR, 'kazakh_history_qa_dataset.csv')
    if not os.path.exists(csv_path):
        print(f"\n❌ Данные не найдены: {csv_path}")
        print("Сначала запустите: cd data && python load_dataset.py")
        sys.exit(1)
    
    # Выбор моделей для fine-tuning
    print("\n" + "="*60)
    print("ВЫБОР МОДЕЛЕЙ ДЛЯ FINE-TUNING")
    print("="*60)
    print("1. Только Mistral-7B (рекомендуется, 7B параметров, 30-60 мин)")
    print("2. Только Qwen2.5-3B (легче, уже обучен на истории, 20-30 мин)")
    print("3. Обе модели (сначала Mistral, потом Qwen, ~1-1.5 часа)")
    print("4. Пропустить fine-tuning")
    
    choice = input("\nВыберите опцию (1/2/3/4): ").strip()
    
    success_count = 0
    
    if choice == '1':
        output_path = os.path.join(MODELS_DIR, "finetuned_mistral")
        if finetune_mistral(output_path):
            success_count += 1
            
    elif choice == '2':
        output_path = os.path.join(MODELS_DIR, "finetuned_qwen")
        if finetune_qwen(output_path):
            success_count += 1
            
    elif choice == '3':
        # Сначала Mistral
        output_path_mistral = os.path.join(MODELS_DIR, "finetuned_mistral")
        if finetune_mistral(output_path_mistral):
            success_count += 1
        
        # Очищаем память перед следующей моделью
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        
        # Затем Qwen
        output_path_qwen = os.path.join(MODELS_DIR, "finetuned_qwen")
        if finetune_qwen(output_path_qwen):
            success_count += 1
            
    elif choice == '4':
        print("\nПропускаем fine-tuning.")
    else:
        print("\n❌ Неверный выбор!")
        sys.exit(1)
    
    # Итоги
    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ FINE-TUNING")
    print("="*60)
    print(f"✅ Успешно дообучено моделей: {success_count}")
    
    if success_count > 0:
        print("\n📁 Сохраненные модели:")
        if os.path.exists(os.path.join(MODELS_DIR, "finetuned_mistral")):
            print("  - models/finetuned_mistral/")
        if os.path.exists(os.path.join(MODELS_DIR, "finetuned_qwen")):
            print("  - models/finetuned_qwen/")
    
    print("\n" + "="*60)
    print("СЛЕДУЮЩИЕ ШАГИ:")
    print("="*60)
    print("1. Оценить базовые модели: python baseline_eval.py")
    print("2. Оценить дообученные модели: python finetuned_eval.py")
    print("3. Запустить чат-бота: cd ../app && streamlit run streamlit_app.py")