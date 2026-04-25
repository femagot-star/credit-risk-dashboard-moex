"""
Метрики кредитного риска: Z-спред, разложение спреда, PD/LGD/EL, безрисковая кривая по узлам.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import TypedDict

import numpy as np
from scipy.optimize import newton


class ZSpreadDecomposition(TypedDict):
    """Результат разложения Z-спреда на компоненты (см. методичку этапа 3)."""

    z_spread: float
    liquidity_premium: float
    credit_spread: float
    hazard_rate: float
    expected_loss: float
    credit_risk_premium: float
    probability_of_default: float


def linear_zero_curve(
    times_years: Sequence[float],
    zero_rates: Sequence[float],
) -> Callable[[float], float]:
    """
    Строит функцию спотовой ставки r(t) линейной интерполяцией между узлами (например ОФЗ).

    Вне диапазона узлов - константа на крайних значениях (flat extrapolation).
    """
    t_arr = np.asarray(times_years, dtype=float)
    r_arr = np.asarray(zero_rates, dtype=float)
    if t_arr.ndim != 1 or r_arr.ndim != 1 or t_arr.size != r_arr.size:
        raise ValueError("times_years и zero_rates должны быть одномерными массивами одинаковой длины.")
    if t_arr.size < 2:
        raise ValueError("Нужно минимум два узла для интерполяции.")
    order = np.argsort(t_arr)
    t_sorted = t_arr[order]
    r_sorted = r_arr[order]
    if np.any(np.diff(t_sorted) <= 0):
        raise ValueError("Узлы times_years должны быть строго возрастающими после сортировки.")

    def curve(t: float) -> float:
        x = float(t)
        if x <= t_sorted[0]:
            return float(r_sorted[0])
        if x >= t_sorted[-1]:
            return float(r_sorted[-1])
        return float(np.interp(x, t_sorted, r_sorted))

    return curve


def cashflows_for_valuation(
    valuation: date,
    payment_flows: Sequence[tuple[date, float]],
    *,
    days_in_year: float = 365.25,
) -> list[tuple[float, float]]:
    """
    Строит список (t в годах, CF) для даты оценки: учитываются только выплаты строго после valuation.

    t = (дата_выплаты - valuation).days / days_in_year - упрощённый ACT/365.25.
    """
    out: list[tuple[float, float]] = []
    for pay_d, cf in payment_flows:
        if pay_d <= valuation:
            continue
        delta_days = (pay_d - valuation).days
        if delta_days <= 0:
            continue
        t = float(delta_days) / float(days_in_year)
        out.append((t, float(cf)))
    out.sort(key=lambda x: x[0])
    return out


def calculate_z_spread(
    bond_price: float,
    cashflow_schedule: Sequence[tuple[float, float]],
    risk_free_curve_func: Callable[[float], float],
    *,
    initial_guess: float = 0.01,
    maxiter: int = 100,
    compounding_freq: float = 2.0,
) -> float:
    """
    Z-спред: постоянная добавка z к r(t), PV потоков = цена, решается методом Ньютона.

    Параметры
    ---------
    bond_price : float
        Рыночная цена облигации (грязная).
    cashflow_schedule : Sequence[tuple[float, float]]
        Список пар (t_i, CF_i): время в годах и денежный поток.
    risk_free_curve_func : Callable[[float], float]
        Функция r(t) - безрисковая спот-ставка для срока t (годовая, десятичная).
    initial_guess : float
        Начальное приближение Z-спреда.
    maxiter : int
        Максимальное число итераций.
    compounding_freq : float
        Частота начисления процентов в год (1 - годовое, 2 - полугодовое, 4 - квартальное).
        По умолчанию 1 (упрощённая формула). Для полугодовых купонов передайте 2.

    Формула дисконтирования:
        PV = sum( CF_i / (1 + (r(t_i) + z) / freq) ** (freq * t_i) )
    """
    if bond_price <= 0:
        raise ValueError("bond_price должен быть положительным.")
    if not cashflow_schedule:
        raise ValueError("cashflow_schedule не должен быть пустым.")
    if compounding_freq <= 0:
        raise ValueError("compounding_freq должна быть положительной.")

    times = np.array([t for t, _ in cashflow_schedule], dtype=float)
    flows = np.array([cf for _, cf in cashflow_schedule], dtype=float)
    if np.any(times <= 0):
        raise ValueError("Все времена потоков должны быть положительными.")
    if np.any(~np.isfinite(times)) or np.any(~np.isfinite(flows)):
        raise ValueError("Времена и потоки должны быть конечными числами.")

    freq = float(compounding_freq)

    def pv_residual(z: float) -> float:
        total = 0.0
        for t, cf in zip(times, flows, strict=True):
            rate = risk_free_curve_func(float(t)) + z
            disc = 1.0 / (1.0 + rate / freq) ** (freq * t)
            total += float(cf) * disc
        return total - bond_price

    try:
        z = newton(pv_residual, initial_guess, maxiter=maxiter)
    except (RuntimeError, ValueError) as e:
        raise RuntimeError("Не удалось сойтись при расчёте Z-спреда (метод Ньютона).") from e
    return float(z)


def decompose_z_spread(
    z_spread: float,
    avg_amihud_illiquidity: float,
    lgd: float = 0.60,
    *,
    hazard_horizon_years: float = 1.0,
    liquidity_alpha: float = 0.0001,
    liquidity_beta: float = 0.05,
) -> ZSpreadDecomposition:
    """
    Разложение Z-спреда по схеме этапа 3 (ликвидность + кредитный блок).

    PD за горизонт: 1 - exp(-lambda * T) при экспоненциальном времени до дефолта.
    """
    if lgd <= 0 or lgd > 1:
        raise ValueError("lgd должна быть в (0, 1].")
    if hazard_horizon_years <= 0:
        raise ValueError("hazard_horizon_years должен быть положительным.")

    liquidity_premium = liquidity_alpha + liquidity_beta * float(avg_amihud_illiquidity)
    credit_spread = max(float(z_spread) - liquidity_premium, 0.0)
    hazard_rate = credit_spread / lgd
    expected_loss = hazard_rate * lgd
    credit_risk_premium = credit_spread - expected_loss
    pd_horizon = 1.0 - float(np.exp(-hazard_rate * hazard_horizon_years))

    return {
        "z_spread": float(z_spread),
        "liquidity_premium": float(liquidity_premium),
        "credit_spread": float(credit_spread),
        "hazard_rate": float(hazard_rate),
        "expected_loss": float(expected_loss),
        "credit_risk_premium": float(credit_risk_premium),
        "probability_of_default": float(pd_horizon),
    }


def expected_loss_from_pd_lgd(probability_of_default: float, lgd: float) -> float:
    """EL = PD * LGD."""
    if not 0.0 <= probability_of_default <= 1.0:
        raise ValueError("probability_of_default должна быть в [0, 1].")
    if not 0.0 < lgd <= 1.0:
        raise ValueError("lgd должна быть в (0, 1].")
    return float(probability_of_default * lgd)

def calculate_z_spread_continuous(
    bond_price: float,
    cashflow_schedule: Sequence[tuple[float, float]],
    risk_free_curve_func: Callable[[float], float],
    *,
    initial_guess: float = 0.01,
    maxiter: int = 100,
) -> float:
    """
    Z-спред с непрерывным начислением (соответствует методологии MOEX).
    """
    if bond_price <= 0:
        raise ValueError("bond_price должен быть положительным.")
    if not cashflow_schedule:
        raise ValueError("cashflow_schedule не должен быть пустым.")

    times = np.array([t for t, _ in cashflow_schedule], dtype=float)
    flows = np.array([cf for _, cf in cashflow_schedule], dtype=float)

    def pv_residual(z: float) -> float:
        total = 0.0
        for t, cf in zip(times, flows):
            r = risk_free_curve_func(t)          # непрерывная ставка
            total += cf * np.exp(-(r + z) * t)
        return total - bond_price

    try:
        z = newton(pv_residual, initial_guess, maxiter=maxiter)
    except (RuntimeError, ValueError) as e:
        raise RuntimeError("Не удалось сойтись при расчёте Z-спреда (метод Ньютона).") from e
    return float(z)