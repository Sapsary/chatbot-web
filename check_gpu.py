import torch
import sys

print("="*60)
print("ПРОВЕРКА GPU")
print("="*60)

print(f"PyTorch версия: {torch.__version__}")
print(f"CUDA доступен: {torch.cuda.is_available()}")
print(f"CUDA версия: {torch.version.cuda if torch.cuda.is_available() else 'Не установлен'}")

if torch.cuda.is_available():
    print(f"Количество GPU: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("\n❌ CUDA НЕ ДОСТУПЕН!")
    print("\nВозможные причины:")
    print("1. Нет видеокарты NVIDIA")
    print("2. Не установлены драйверы NVIDIA")
    print("3. Не установлен CUDA Toolkit")
    print("4. Установлен CPU-вариант PyTorch")
    
    print("\nВаша видеокарта:")
    import subprocess
    try:
        result = subprocess.run(['wmic', 'path', 'win32_VideoController', 'get', 'name'], 
                               capture_output=True, text=True)
        print(result.stdout)
    except:
        print("Не удалось определить")