import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    """Загружает сырые данные."""
    return pd.read_csv(path, encoding='utf-8-sig')

def clean_text(text: str) -> str:
    """Базовая очистка текста."""
    return str(text).strip()
