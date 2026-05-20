"""Общие метрики для оценки моделей"""
from rouge_score import rouge_scorer
from sacrebleu import corpus_bleu
from sklearn.metrics import f1_score
import numpy as np
import re

def normalize_text(text):
    """Нормализация текста для сравнения"""
    if not text:
        return ""
    # Приводим к нижнему регистру
    text = text.lower()
    # Убираем пунктуацию
    text = re.sub(r'[^\w\s]', '', text)
    # Убираем лишние пробелы
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def calculate_bleu(predictions, references):
    """Расчет BLEU с нормализацией"""
    if not predictions or not references:
        return 0.0
    
    # Нормализуем тексты
    preds_norm = [normalize_text(p) for p in predictions]
    refs_norm = [[normalize_text(r)] for r in references]
    
    try:
        bleu = corpus_bleu(preds_norm, refs_norm, force=True)
        return bleu.score
    except Exception as e:
        print(f"BLEU error: {e}")
        return 0.0

def calculate_rouge(predictions, references):
    """Расчет ROUGE с нормализацией"""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    for pred, ref in zip(predictions, references):
        if not pred or not ref:
            rouge1_scores.append(0.0)
            rouge2_scores.append(0.0)
            rougeL_scores.append(0.0)
            continue
            
        pred_norm = normalize_text(pred)
        ref_norm = normalize_text(ref)
        
        try:
            scores = scorer.score(ref_norm, pred_norm)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        except:
            rouge1_scores.append(0.0)
            rouge2_scores.append(0.0)
            rougeL_scores.append(0.0)
    
    return {
        'ROUGE-1': np.mean(rouge1_scores) if rouge1_scores else 0.0,
        'ROUGE-2': np.mean(rouge2_scores) if rouge2_scores else 0.0,
        'ROUGE-L': np.mean(rougeL_scores) if rougeL_scores else 0.0
    }

def calculate_f1(predictions, references):
    """Упрощенный расчет F1 на уровне слов"""
    f1_scores = []
    
    for pred, ref in zip(predictions, references):
        if not pred or not ref:
            f1_scores.append(0.0)
            continue
        
        pred_tokens = set(normalize_text(pred).split())
        ref_tokens = set(normalize_text(ref).split())
        
        if not pred_tokens or not ref_tokens:
            f1_scores.append(0.0)
            continue
            
        intersection = pred_tokens.intersection(ref_tokens)
        precision = len(intersection) / len(pred_tokens) if pred_tokens else 0
        recall = len(intersection) / len(ref_tokens) if ref_tokens else 0
        
        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2 * precision * recall / (precision + recall))
    
    return np.mean(f1_scores) if f1_scores else 0.0