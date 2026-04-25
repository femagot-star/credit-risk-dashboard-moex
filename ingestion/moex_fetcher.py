"""
Клиент MOEX ISS для облигаций: поиск бумаг, исторические ряды, детальная информация.
"""

from __future__ import annotations

from typing import Any
import pandas as pd
import requests
import streamlit as st
from datetime import datetime

# Базовый URL ISS
ISS_BASE = "https://iss.moex.com/iss"

# Типичные доски рынка облигаций
DEFAULT_BOND_BOARD = "TQOB"
_HISTORY_PAGE_SIZE = 100


class MoexFetcherError(RuntimeError):
    """Ошибка при обращении к MOEX ISS."""


def _normalize_date(value: str | pd.Timestamp) -> str:
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return str(value)[:10]


def _iss_get_json(path: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    url = f"{ISS_BASE.rstrip('/')}/{path.lstrip('/')}"
    response = requests.get(url, params=params or {}, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _table_to_dataframe(payload: dict[str, Any], table_key: str) -> pd.DataFrame:
    block = payload.get(table_key)
    if not isinstance(block, dict):
        raise MoexFetcherError(f"Нет таблицы '{table_key}' или неверный формат.")
    columns = block.get("columns")
    rows = block.get("data")
    if not isinstance(columns, list) or not isinstance(rows, list):
        raise MoexFetcherError(f"Таблица '{table_key}' не содержит columns/data.")
    return pd.DataFrame(rows, columns=columns)


@st.cache_data(ttl=3600, show_spinner=False)
def search_bonds(query: str, *, timeout: float = 30.0) -> pd.DataFrame:
    q = (query or "").strip()
    if not q:
        raise ValueError("query не должен быть пустым.")
    payload = _iss_get_json(
        "securities.json",
        params={
            "q": q,
            "iss.only": "securities",
            "securities.columns": "secid,shortname,name,isin,type,group,primary_boardid,marketprice_boardid,is_traded",
        },
        timeout=timeout,
    )
    df = _table_to_dataframe(payload, "securities")
    if df.empty:
        return df
    mask = df["type"].astype(str).str.contains("bond", case=False, na=False)
    df = df.loc[mask].copy()
    df.columns = [str(c).upper() for c in df.columns]
    return df.reset_index(drop=True)


def get_bond_history(
    secid: str,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    board: str = DEFAULT_BOND_BOARD,
    *,
    timeout: float = 30.0,
) -> pd.DataFrame:
    sid = (secid or "").strip()
    if not sid:
        raise ValueError("secid не должен быть пустым.")
    start_s = _normalize_date(start_date)
    end_s = _normalize_date(end_date)
    path = f"history/engines/stock/markets/bonds/boards/{board}/securities/{sid}.json"
    frames = []
    start_row = 0
    while True:
        payload = _iss_get_json(
            path,
            params={
                "from": start_s,
                "till": end_s,
                "iss.only": "history",
                "history.columns": "TRADEDATE,CLOSE,VOLUME,ACCINT",
                "start": start_row,
            },
            timeout=timeout,
        )
        chunk = _table_to_dataframe(payload, "history")
        if chunk.empty:
            break
        frames.append(chunk)
        if len(chunk) < _HISTORY_PAGE_SIZE:
            break
        start_row += _HISTORY_PAGE_SIZE
    if not frames:
        out = pd.DataFrame(columns=["TRADEDATE", "CLOSE", "VOLUME", "ACCINT"])
        out["TRADEDATE"] = pd.to_datetime(out["TRADEDATE"])
        return out.set_index("TRADEDATE")
    df = pd.concat(frames, ignore_index=True)
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
    for col in ("CLOSE", "VOLUME", "ACCINT"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates(subset=["TRADEDATE"], keep="last").sort_values("TRADEDATE")
    return df.set_index("TRADEDATE")

@st.cache_data(ttl=3600, show_spinner=False)
def get_bond_details(secid: str, board: str = DEFAULT_BOND_BOARD, timeout: float = 30.0) -> dict[str, Any]:
    """
    Получает детальную информацию об облигации: статические параметры,
    рыночные данные и расчётные показатели доходности.
    Возвращает словарь с нужными полями.
    """
    if not secid:
        raise ValueError("secid не должен быть пустым.")
    path = f"engines/stock/markets/bonds/boards/{board}/securities/{secid}.json"
    params = {
        "iss.only": "securities,marketdata,marketdata_yields",
        "securities.columns": (
            "SECID,SHORTNAME,ISIN,MATDATE,COUPONPERCENT,COUPONVALUE,"
            "FACEVALUE,ISSUESIZE,ISSUESIZEPLACED,NEXTCOUPON,ACCRUEDINT"
        ),
        "marketdata.columns": (
            "LAST,YIELD,DURATION,VOLTODAY,VALTODAY"
        ),
        "marketdata_yields.columns": (
            "EFFECTIVEYIELD,ZSPREADBP,GSPREADBP"
        ),
    }
    try:
        payload = _iss_get_json(path, params=params, timeout=timeout)
    except Exception as e:
        raise MoexFetcherError(f"Не удалось получить детали для {secid}: {e}")

    securities_data = _table_to_dataframe(payload, "securities")
    marketdata_data = _table_to_dataframe(payload, "marketdata")
    yields_data = _table_to_dataframe(payload, "marketdata_yields")

    if securities_data.empty:
        raise MoexFetcherError(f"Нет данных в securities для {secid}")

    row = securities_data.iloc[0]
    result = {
        "secid": secid,
        "shortname": row.get("SHORTNAME", ""),
        "isin": row.get("ISIN", ""),
        "facevalue": row.get("FACEVALUE"),
        "issuesize": row.get("ISSUESIZE") or row.get("ISSUESIZEPLACED"),
        "maturity_date": row.get("MATDATE"),
        "coupon_percent": row.get("COUPONPERCENT"),
        "coupon_value": row.get("COUPONVALUE"),
        "next_coupon": row.get("NEXTCOUPON"),
        "accrued_int": row.get("ACCRUEDINT"),
    }

    # Рыночные данные
    if not marketdata_data.empty:
        md = marketdata_data.iloc[0]
        result["last_price"] = md.get("LAST")
        result["yield_market"] = md.get("YIELD")
        result["duration_days"] = md.get("DURATION")
        result["volume_units"] = md.get("VOLTODAY")
        result["volume_rub"] = md.get("VALTODAY")
    else:
        result["last_price"] = result["yield_market"] = None
        result["duration_days"] = result["volume_units"] = result["volume_rub"] = None

    # Расчётные показатели доходности и спредов
    if not yields_data.empty:
        yd = yields_data.iloc[0]
        result["effective_yield"] = yd.get("EFFECTIVEYIELD")
        result["zspread_bp"] = yd.get("ZSPREADBP")
        result["gspread_bp"] = yd.get("GSPREADBP")
    else:
        result["effective_yield"] = result["zspread_bp"] = result["gspread_bp"] = None

    return result

def _fetch_coupons(secid: str, timeout: float = 30.0) -> list[dict]:
    """Возвращает список купонов для облигации."""
    url = f"{ISS_BASE}/securities/{secid}/bondization/coupons.json"
    try:
        resp = requests.get(url, params={"limit": 100}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        coupons_block = data.get('coupons', {})
        columns = coupons_block.get('columns', [])
        rows = coupons_block.get('data', [])
        return [dict(zip(columns, row)) for row in rows]
    except Exception:
        return []

def _fetch_amortizations(secid: str, timeout: float = 30.0) -> list[dict]:
    """Возвращает список амортизаций для облигации."""
    url = f"{ISS_BASE}/securities/{secid}/bondization/amortizations.json"
    try:
        resp = requests.get(url, params={"limit": 100}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        amort_block = data.get('amortizations', {})
        columns = amort_block.get('columns', [])
        rows = amort_block.get('data', [])
        return [dict(zip(columns, row)) for row in rows]
    except Exception:
        return []

@st.cache_data(ttl=3600, show_spinner=False)
def get_ofz_zero_curve(date_str: str | None = None) -> pd.DataFrame:
    """
    Загружает кривую бескупонной доходности (G-кривую) с MOEX.
    Возвращает DataFrame с колонками 'tenor_years' и 'zero_rate'.
    """
    from datetime import datetime, timedelta

    base_date = datetime.strptime(date_str, "%Y-%m-%d") if date_str else datetime.today()
    max_attempts = 5

    for attempt in range(max_attempts):
        attempt_date = base_date - timedelta(days=attempt)
        params = {'date': attempt_date.strftime("%Y-%m-%d")}
        try:
            resp = requests.get(
                f"{ISS_BASE}/engines/stock/zcyc/securities.json",
                params=params,
                timeout=30.0
            )
            resp.raise_for_status()
            data = resp.json()

            # Извлекаем данные из секции "yearyields"
            yearyields_block = data.get('yearyields', {})
            columns = yearyields_block.get('columns', [])
            rows = yearyields_block.get('data', [])

            if not rows:
                continue  # пробуем предыдущий день

            # Находим индексы колонок "period" и "value"
            try:
                period_idx = columns.index('period')
                value_idx = columns.index('value')
            except ValueError:
                continue

            tenors = []
            rates = []
            for row in rows:
                period = float(row[period_idx])
                value_percent = float(row[value_idx])
                tenors.append(period)
                rates.append(value_percent / 100.0)  # переводим проценты в долю

            return pd.DataFrame({'tenor_years': tenors, 'zero_rate': rates})

        except Exception as e:
            print(f"Ошибка загрузки G-кривой за {attempt_date.date()}: {e}")
            continue

    # Если ничего не нашли — возвращаем пустой DataFrame
    return pd.DataFrame(columns=['tenor_years', 'zero_rate'])


def create_cashflow_table(bond_details: dict) -> pd.DataFrame:
    """
    Создает таблицу (DataFrame) с денежными потоками из данных, полученных от get_bond_details.
    """
    import pandas as pd
    from datetime import datetime

    cashflows = []

    # Обрабатываем купоны
    for coupon in bond_details.get('coupons', []):
        try:
            pay_date = coupon.get('coupondate')
            amount = coupon.get('value')
            if pay_date and amount is not None:
                date_obj = datetime.strptime(pay_date, '%Y-%m-%d').date()
                if date_obj >= datetime.now().date():
                    cashflows.append({
                        'payment_date': date_obj,
                        'amount_rub': float(amount),
                        'type': 'coupon'
                    })
        except Exception:
            continue

    # Обрабатываем амортизации
    for amort in bond_details.get('amortizations', []):
        try:
            pay_date = amort.get('amortdate')
            amount = amort.get('value')
            if pay_date and amount is not None:
                date_obj = datetime.strptime(pay_date, '%Y-%m-%d').date()
                if date_obj >= datetime.now().date():
                    cashflows.append({
                        'payment_date': date_obj,
                        'amount_rub': float(amount),
                        'type': 'amortization'
                    })
        except Exception:
            continue

    # --- Добавляем погашение номинала ---
    if bond_details.get('maturity_date'):
        try:
            mat_date = datetime.strptime(bond_details['maturity_date'], '%Y-%m-%d').date()
            if mat_date >= datetime.now().date():
                face_value = float(bond_details.get('facevalue', 1000))
                cashflows.append({
                    'payment_date': mat_date,
                    'amount_rub': face_value,
                    'type': 'principal'
                })
        except Exception as e:
            print(f"Ошибка добавления номинала: {e}")

    cashflows.sort(key=lambda x: x['payment_date'])
    df = pd.DataFrame(cashflows)[['payment_date', 'amount_rub']]
    return df