# ingestion/rating_map.py
"""
Соответствие вероятности дефолта (PD) рейтинговым категориям
на основе исторических данных АО «Эксперт РА» (на 01.01.2026).
Источник: https://raexpert.ru/ (Статистика дефолтов)
"""
import pandas as pd

# Данные из Таблицы 7 отчета "Рейтинговые категории" (январь 2026)
# Частота дефолтов на горизонте 1 года
_PD_MAPPING = [
    ("ruAAA", 0.00),
    ("ruAA+", 0.05),  # в таблице прочерк, консервативно ставим 0
    ("ruAA", 0.22),
    ("ruAA-", 0.385),  # прочерк
    ("ruA+", 0.55),
    ("ruA", 0.69),
    ("ruA-", 0.9),
    ("ruBBB+", 1.12),
    ("ruBBB", 2.07),
    ("ruBBB-", 2.54),
    ("ruBB+", 3.03),
    ("ruBB", 4.84),
    ("ruBB-", 6.42),
    ("ruB+", 9.92),
    ("ruB", 11.670),
    ("ruB-", 12.9),
    ("ruCCC", 13.64),
    ("ruCC", 28.57),
    ("ruC", 100.00),
]


# Преобразуем проценты в доли для сравнения
RATING_PD_THRESHOLDS = [(rating, pd_percent / 100.0) for rating, pd_percent in _PD_MAPPING]

def get_implied_rating(pd_value: float) -> str:
    """
    Возвращает подразумеваемый рейтинг Эксперт РА на основе значения PD (в долях, например 0.05 = 5%).
    """
    if pd_value is None or pd.isna(pd_value):
        return "Н/Д"
    # Находим рейтинг с ближайшим значением PD снизу
    best_rating = "ruC"
    for rating, threshold in RATING_PD_THRESHOLDS:
        if pd_value <= threshold:
            best_rating = rating
            break
    return best_rating


# Преобразуем проценты в доли для сравнения
RATING_PD_THRESHOLDS = [(rating, pd_percent / 100.0) for rating, pd_percent in _PD_MAPPING]

def get_implied_rating(pd_value: float) -> str:
    """
    Возвращает подразумеваемый рейтинг Эксперт РА на основе значения PD (в долях, например 0.05 = 5%).
    """
    if pd_value is None or pd.isna(pd_value):
        return "Н/Д"
    # Находим рейтинг с ближайшим значением PD снизу
    best_rating = "ruC"
    for rating, threshold in RATING_PD_THRESHOLDS:
        if pd_value <= threshold:
            best_rating = rating
            break
    return best_rating