import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd

def test_no_leakage_between_splits():
    """Проверяет, что variant_group_id не пересекаются между train, val и test."""
    df = pd.read_csv('data/raw/datasefull.csv', encoding='utf-8-sig')
    
    train_groups = set(df[df['example_id'].str.startswith('E1-train')]['variant_group_id'])
    val_groups = set(df[df['example_id'].str.startswith('E1-validation')]['variant_group_id'])
    test_groups = set(df[df['example_id'].str.startswith('E1-test')]['variant_group_id'])
    
    assert train_groups.isdisjoint(val_groups), "Утечка: train и validation пересекаются!"
    assert train_groups.isdisjoint(test_groups), "Утечка: train и test пересекаются!"
    assert val_groups.isdisjoint(test_groups), "Утечка: validation и test пересекаются!"
