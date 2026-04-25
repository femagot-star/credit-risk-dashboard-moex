"""
Интерактивный дашборд: поиск облигации на MOEX, история котировок, разложение Z-спреда.
Запуск из корня проекта: streamlit run app.py
"""

from __future__ import annotations

import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Корень репозитория в sys.path (на случай запуска не из CWD)
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ingestion import (
    calculate_z_spread,
    cashflows_for_valuation,
    decompose_z_spread,
    get_bond_history,
    linear_zero_curve,
    search_bonds,
    get_bond_details,
    create_cashflow_table, 
    get_ofz_zero_curve,
    MoexFetcherError,
    calculate_z_spread_continuous
)
from ingestion.moex_fetcher import create_cashflow_table, get_ofz_zero_curve, MoexFetcherError, _fetch_coupons, _fetch_amortizations

from ingestion.rating_map import get_implied_rating


def _as_date(val: object) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    return pd.Timestamp(val).date()


def _payment_pairs_from_df(cf_df: pd.DataFrame) -> list[tuple[date, float]]:
    need = {"payment_date", "amount_rub"}
    if not need.issubset(cf_df.columns):
        return []
    out: list[tuple[date, float]] = []
    for _, row in cf_df.dropna(how="all").iterrows():
        if pd.isna(row.get("payment_date")) or pd.isna(row.get("amount_rub")):
            continue
        out.append((_as_date(row["payment_date"]), float(row["amount_rub"])))
    return out


def _rf_nodes_from_df(rf_df: pd.DataFrame) -> tuple[list[float], list[float]]:
    need = {"tenor_years", "zero_rate"}
    if not need.issubset(rf_df.columns):
        return [], []
    d = rf_df.dropna(subset=["tenor_years", "zero_rate"], how="any")
    if d.empty:
        return [], []
    return d["tenor_years"].astype(float).tolist(), d["zero_rate"].astype(float).tolist()


def _default_cf_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "payment_date": [date(2026, 6, 15), date(2026, 12, 15), date(2027, 6, 15)],
            "amount_rub": [35.0, 35.0, 1035.0],
        }
    )


def _default_rf_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenor_years": [0.25, 0.5, 1.0, 2.0, 5.0],
            "zero_rate": [0.16, 0.16, 0.155, 0.15, 0.145],
        }
    )


st.set_page_config(
    page_title="Кредитный риск - облигации",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "cf_pay_table" not in st.session_state:
    st.session_state.cf_pay_table = _default_cf_table()
if "rf_nodes_table" not in st.session_state:
    st.session_state.rf_nodes_table = _default_rf_table()

st.title("Анализ кредитного риска (российские облигации)")
st.caption(
    "Данные котировок - MOEX ISS. Вкладка Z-спреда: режим «иллюстрация» или расчёт по PV с купонным графиком и кривой безрисковых ставок."
)

# --- Боковая панель: поиск и период -------------------------------------------------
with st.sidebar:
    st.subheader("Поиск бумаги")
    q = st.text_input("Тикер, ISIN или фрагмент названия", value="ОФЗ")
    search_btn = st.button("Найти облигации", type="primary")

    st.subheader("История")
    end_d = st.date_input("Дата окончания", value=date.today())
    start_d = st.date_input(
        "Дата начала",
        value=min(date.today() - timedelta(days=730), end_d),
    )
    board_override = st.selectbox(
        "Доска (если ряд пуст - смените)",
        options=["(из поиска)", "TQOB", "TQCB"],
        index=0,
        help="TQOB - типично ОФЗ; TQCB - корпоративный рынок.",
    )

    st.subheader("Параметры разложения Z-спреда")
    z_level = st.slider("Уровень Z-спреда (доля)", min_value=0.0, max_value=0.9, value=0.01, step=0.001)
    amihud = st.number_input("Средний Amihud (илликвидность)", min_value=0.0, value=1e-5, format="%.6f")
    lgd = st.slider("LGD", min_value=0.05, max_value=1.0, value=0.60)

if search_btn and q.strip():
    try:
        hits = search_bonds(q.strip())
        st.session_state["bond_hits"] = hits
    except (MoexFetcherError, ValueError, requests.RequestException, OSError) as e:
        st.session_state.pop("bond_hits", None)
        st.error(f"Ошибка поиска: {e}")

if "bond_hits" not in st.session_state:
    st.session_state["bond_hits"] = pd.DataFrame()

hits_df: pd.DataFrame = st.session_state["bond_hits"]

secid = None
primary_board = "TQOB"

if hits_df is not None and not hits_df.empty:
   
    # --- СВОДНАЯ ТАБЛИЦА ПО ВСЕМ ВЫПУСКАМ С ВЫБОРОМ СТРОКИ ---
    if not hits_df.empty:
        st.subheader("Сводная информация по выпускам (кликните строку для выбора)")

        # Кнопка для загрузки деталей
        if st.button("📊 Загрузить детали по всем выпускам"):
            with st.spinner("Загрузка детальной информации..."):
                detailed_rows = []
                progress_bar = st.progress(0)
                total = len(hits_df)
                # Итерируемся по каждой строке hits_df
                for i, (_, row) in enumerate(hits_df.iterrows()):
                    sec = row["SECID"]
                    board_for_sec = row.get("PRIMARY_BOARDID", "TQCB")
                    try:
                        details = get_bond_details(sec, board_for_sec)

                        # Расчёт производных величин
                        face = float(details.get("facevalue", 1000))
                        issue_size = details.get("issuesize")
                        if issue_size is not None:
                            issue_volume_mln = float(issue_size) * face / 1_000_000
                        else:
                            issue_volume_mln = None

                        days_to_maturity = None
                        if details.get("maturity_date"):
                            try:
                                mat = datetime.strptime(details["maturity_date"], "%Y-%m-%d")
                                days_to_maturity = (mat - datetime.now()).days
                            except:
                                pass

                        duration_years = None
                        if details.get("duration_days") is not None:
                            duration_years = float(details["duration_days"]) / 365.0

                        volume_mln = None
                        if details.get("volume_rub") is not None:
                            volume_mln = float(details["volume_rub"]) / 1_000_000

                        combined = {
                            "SECID": sec,
                            "SHORTNAME": details.get("shortname", ""),
                            "ISIN": details.get("isin", ""),
                            "Объем эмиссии, млн руб.": f"{issue_volume_mln:.2f}" if issue_volume_mln else "",
                            "Дата погашения": details.get("maturity_date", ""),
                            "Ставка купона, %": details.get("coupon_percent", ""),
                            "Дней до погашения": days_to_maturity,
                            "Цена, %": details.get("last_price", ""),
                            "Эфф. доходность, %": details.get("effective_yield", ""),
                            "Дюрация, лет": f"{duration_years:.2f}" if duration_years else "",
                            "Z-спред, б.п.": details.get("zspread_bp", ""),
                            "Объем торгов, млн руб.": f"{volume_mln:.2f}" if volume_mln else "",
                        }
                    except Exception as e:
                        # Если данные не загрузились, оставляем только базовые поля
                        combined = {
                            "SECID": sec,
                            "SHORTNAME": row.get("SHORTNAME", ""),
                            "ISIN": row.get("ISIN", ""),
                            "Объем эмиссии, млн руб.": "",
                            "Дата погашения": "",
                            "Ставка купона, %": "",
                            "Дней до погашения": None,
                            "Цена, %": "",
                            "Эфф. доходность, %": "",
                            "Дюрация, лет": "",
                            "Z-спред, б.п.": "",
                            "Объем торгов, млн руб.": "",
                        }
                        st.warning(f"Не удалось загрузить детали для {sec}: {e}")

                    detailed_rows.append(combined)
                    progress_bar.progress((i + 1) / total)

                progress_bar.empty()
                st.session_state["detailed_table"] = pd.DataFrame(detailed_rows)
                st.success("Детали загружены!")

        # Если таблица уже есть, показываем её с возможностью выбора строки
        if "detailed_table" in st.session_state and not st.session_state["detailed_table"].empty:
            event = st.dataframe(
                st.session_state["detailed_table"],
                hide_index=True,
                use_container_width=True,
                on_select="rerun",
                selection_mode="single-row",
                key="bond_selector",
            )
            # Обработка выбора строки
            if event.selection.rows:
                selected_index = event.selection.rows[0]
                selected_secid = st.session_state["detailed_table"].iloc[selected_index]["SECID"]
                st.session_state["selected_secid"] = selected_secid
                st.success(f"Выбрана облигация: {selected_secid}")
        else:
            st.info("Нажмите кнопку выше, чтобы загрузить детальную информацию по всем выпускам.")

    # --- НОВЫЙ БЛОК: АНАЛИЗ PD ЭМИТЕНТА ---
    if "detailed_table" in st.session_state and not st.session_state["detailed_table"].empty:
        st.divider()
        st.subheader("🏢 Анализ кредитного риска эмитента (агрегированная PD)")

        pd_df = st.session_state["detailed_table"].copy()
        
        # Извлекаем Z-спред в долях (из б.п. / 10000) и рассчитываем PD
        def calc_pd_from_bp(z_bp):
            if pd.isna(z_bp) or z_bp == "":
                return None
            try:
                z = float(z_bp) / 10000.0
                decomp = decompose_z_spread(z, amihud, lgd=lgd)
                return decomp["probability_of_default"]
            except:
                return None

        pd_df["PD_Value"] = pd_df["Z-спред, б.п."].apply(calc_pd_from_bp)
        pd_df["Issue_Size"] = pd.to_numeric(pd_df["Объем эмиссии, млн руб."], errors='coerce').fillna(0)

        valid_pd_df = pd_df.dropna(subset=["PD_Value"])
        
        if not valid_pd_df.empty:
            # 1. Рассчитываем агрегированные метрики PD эмитента
            median_pd = valid_pd_df["PD_Value"].median()
            try:
                weighted_avg_pd = np.average(valid_pd_df["PD_Value"], weights=valid_pd_df["Issue_Size"])
            except:
                weighted_avg_pd = median_pd

            # Получаем подразумеваемый рейтинг
            implied_rating_median = get_implied_rating(median_pd)
            implied_rating_weighted = get_implied_rating(weighted_avg_pd)

            col_met1, col_met2, col_met3 = st.columns(3)
            with col_met1:
                st.metric("Медианная PD эмитента", f"{median_pd:.2%}")
                st.caption(f"Рейтинг: **{implied_rating_median}**")
            with col_met2:
                st.metric("Средневзвешенная PD эмитента", f"{weighted_avg_pd:.2%}")
                st.caption(f"Рейтинг: **{implied_rating_weighted}**")
            with col_met3:
                # Запасной вариант: можно показать разброс или просто информационное сообщение
                st.metric("Оценка по шкале", "Эксперт РА")
                st.caption("на основе стат-ки дефолтов")
            
            # ... (код отрисовки столбчатой диаграммы остается без изменений)
            
            sorted_df = valid_pd_df.sort_values("PD_Value", ascending=False)
            fig_pd = px.bar(
                sorted_df,
                x="SECID",
                y="PD_Value",
                color="PD_Value",
                color_continuous_scale="RdYlGn_r",
                title="Вероятность дефолта (PD, 1 год) по выпускам эмитента",
                labels={"PD_Value": "PD (1 год)", "SECID": "Выпуск"},
                hover_data=["SHORTNAME", "Объем эмиссии, млн руб."]
            )
            fig_pd.update_layout(yaxis_tickformat=".2%", xaxis_tickangle=-45, height=400)
            st.plotly_chart(fig_pd, use_container_width=True)
        else:
            st.info("Нет данных по Z-спреду MOEX для расчёта PD выпусков эмитента.")


    # Определяем secid для дальнейшего анализа
    if "selected_secid" in st.session_state:
        secid = st.session_state["selected_secid"]
        # Также можно автоматически определить primary_board из сохранённых данных
        # Например, из hits_df или из таблицы
    else:
        secid = None
    if "PRIMARY_BOARDID" in hits_df.columns and secid:
        row = hits_df.loc[hits_df["SECID"].astype(str) == secid]
        if not row.empty and pd.notna(row.iloc[0].get("PRIMARY_BOARDID")):
            primary_board = str(row.iloc[0]["PRIMARY_BOARDID"])
            # --- АВТОМАТИЧЕСКАЯ ЗАГРУЗКА ДЕТАЛЕЙ И КУПОНОВ ДЛЯ ВЫБРАННОЙ БУМАГИ ---
            if secid:
                # Проверяем, не сменился ли выбранный SECID
                if "bond_secid" not in st.session_state or st.session_state.bond_secid != secid:
                    with st.spinner(f"Загрузка параметров для {secid}..."):
                        details = get_bond_details(secid, primary_board)
                        if details:
                            # Загружаем купоны и амортизации
                            try:
                                coupons = _fetch_coupons(secid)
                                amortizations = _fetch_amortizations(secid)
                                details['coupons'] = coupons
                                details['amortizations'] = amortizations
                            except Exception as e:
                                st.warning(f"Не удалось загрузить купоны/амортизации: {e}")
                                details['coupons'] = []
                                details['amortizations'] = []
                            
                            st.session_state.bond_details = details
                            st.session_state.bond_secid = secid
                            
                            # Создаём таблицу денежных потоков
                            new_cf_df = create_cashflow_table(details)
                            if not new_cf_df.empty:
                                st.session_state.cf_pay_table = new_cf_df
                                st.success("График выплат загружен автоматически!")
                                st.rerun()   # <-- ВОТ ЗДЕСЬ ПЕРЕЗАПУСК
                            else:
                                st.warning("График выплат пуст.")
                        else:
                            st.error("Не удалось загрузить детали облигации.")

else:
    st.info("Введите запрос и нажмите «Найти облигации».")
    

# --- ПУЗЫРЬКОВАЯ ДИАГРАММА ДОХОДНОСТЬ-ДЮРАЦИЯ ---
if "detailed_table" in st.session_state and not st.session_state["detailed_table"].empty:
    df_bubbles = st.session_state["detailed_table"].copy()

    # Преобразуем нужные столбцы в числа (если они ещё не числа)
    numeric_cols = ["Дней до погашения", "Дюрация, лет", "Эфф. доходность, %", "Объем эмиссии, млн руб."]
    for col in numeric_cols:
        if col in df_bubbles.columns:
            df_bubbles[col] = pd.to_numeric(df_bubbles[col], errors="coerce")

    # Определяем ось X: дюрация, если есть, иначе срок до погашения в годах
    df_bubbles["X_value"] = df_bubbles["Дюрация, лет"].fillna(
        df_bubbles["Дней до погашения"] / 365.25
    )

    # Размер маркера: объём эмиссии (если нет — ставим минимальный, чтобы точка не исчезла)
    df_bubbles["Bubble_size"] = df_bubbles["Объем эмиссии, млн руб."].fillna(100)

    # Оставляем только строки, где есть и X, и Y
    plot_df = df_bubbles.dropna(subset=["X_value", "Эфф. доходность, %"]).copy()

    if not plot_df.empty:
        st.subheader("📈 Диаграмма доходность-дюрация (размер ~ объём эмиссии)")
        fig = px.scatter(
            plot_df,
            x="X_value",
            y="Эфф. доходность, %",
            size="Bubble_size",
            color="SECID",                     # каждая бумага своим цветом
            hover_name="SHORTNAME",
            hover_data={
                "SECID": True,
                "ISIN": True,
                "Дней до погашения": True,
                "Дюрация, лет": True,
                "Объем эмиссии, млн руб.": True,
                "X_value": False,              # скрываем дублирующую информацию
            },
            title="Сравнение выпусков эмитента",
        )

        # --- ДОБАВЛЕНИЕ КРИВОЙ ОФЗ ---
        # Загружаем кривую (используем кэшированную функцию)
        ofz_curve = get_ofz_zero_curve(date.today().isoformat())
        if not ofz_curve.empty:
            # Добавляем линию на тот же график
            fig.add_scatter(
                x=ofz_curve["tenor_years"],
                y=ofz_curve["zero_rate"] * 100,   # переводим долю в проценты
                mode="lines+markers",
                name="Кривая ОФЗ (G-кривая)",
                line=dict(color="white", width=3, dash="dot"),
                marker=dict(size=4, color="white"),
                hovertemplate="<b>ОФЗ</b><br>Срок: %{x:.2f} лет<br>Доходность: %{y:.2f}%<extra></extra>",
            )
        else:
            st.warning("Кривая ОФЗ не загружена, диаграмма без неё.")
        # --- КОНЕЦ ДОБАВЛЕНИЯ ---

        fig.update_layout(
            xaxis_title="Дюрация / Срок до погашения (лет)",
            yaxis_title="Эффективная доходность (%)",
            legend_title="SECID",
            height=500,
        )

        # Включаем возможность выбора точки кликом
        selected_points = st.plotly_chart(
            fig,
            use_container_width=True,
            key="bubble_chart",
            on_select="rerun",
        )

        # Обработка клика: извлекаем SECID и обновляем выбранную бумагу
        if selected_points and selected_points.selection and selected_points.selection.points:
            point = selected_points.selection.points[0]
            # В customdata порядок соответствует hover_data, SECID идёт первым
            if "customdata" in point and point["customdata"]:
                secid_clicked = point["customdata"][0]
                st.session_state["selected_secid"] = secid_clicked
                st.success(f"✅ Выбрана облигация: {secid_clicked} (клик на графике)")
    else:
        st.info("Недостаточно данных для построения диаграммы (нет доходности или срока).")


# --- Загрузка истории и графики ---------------------------------------------------
if secid and start_d <= end_d:
    board = primary_board if board_override == "(из поиска)" else board_override
    with st.spinner("Загрузка истории с MOEX..."):
        try:
            hist = get_bond_history(
                secid,
                start_date=start_d.isoformat(),
                end_date=end_d.isoformat(),
                board=board,
            )
        except (MoexFetcherError, ValueError, requests.RequestException, OSError) as e:
            hist = pd.DataFrame()
            st.warning(f"Не удалось загрузить историю ({board}): {e}")



# --- Продолжение основного кода (графики и т.д.) ---
    if hist is not None and not hist.empty:
        df = hist.reset_index().rename(columns={"TRADEDATE": "Дата"})
        df = df.sort_values("Дата")

        hist_sig = (secid, board, str(df["Дата"].min()), str(df["Дата"].max()), len(df))
        if st.session_state.get("hist_pv_sig") != hist_sig:
            st.session_state.hist_pv_sig = hist_sig
            st.session_state.pop("z_pv_result", None)

        tab1, tab2, tab3 = st.tabs(["Цена, НКД и Объёмы", "Z-спред", "Рыночный риск и ликвидность"])

        with tab1:
            fig1 = go.Figure()
            fig1.add_trace(
                go.Scatter(x=df["Дата"], y=df["CLOSE"], name="Цена закрытия (%)", mode="lines")
            )
            fig1.add_trace(
                go.Scatter(x=df["Дата"], y=df["ACCINT"], name="НКД", mode="lines", yaxis="y2")
            )
            #fig1 = px.bar(title="Объём торгов")
            fig1.update_layout(
                yaxis=dict(title="CLOSE"),
                yaxis2=dict(title="НКД", overlaying="y", side="right"),
                legend=dict(orientation="h"),
                height=420,
                margin=dict(l=40, r=40, t=40, b=40),
            )
            st.plotly_chart(fig1, use_container_width=True)

        
            fig2 = px.bar(df, x="Дата", y="VOLUME", title="Объём торгов")
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)

            st.subheader("Последние наблюдения")
            st.dataframe(
                df.tail(20),
                use_container_width=True,
                hide_index=True,
            )


        with tab2:
            st.subheader("Z-спред (расчёт PV с безрисковой кривой)")

            # Определяем номинал из bond_details
            default_face = 1000.0
            if "bond_details" in st.session_state and st.session_state.bond_details:
                face_str = st.session_state.bond_details.get("facevalue")
                if face_str is not None:
                    try:
                        default_face = float(face_str)
                    except (ValueError, TypeError):
                        pass

            col_nom, col_guess, col_step = st.columns(3)
            with col_nom:
                nominal = st.number_input(
                    "Номинал, руб.",
                    min_value=1.0,
                    value=default_face,
                    step=100.0,
                    key="nominal_z_pv",
                )
            with col_guess:
                z_guess = st.number_input(
                    "Начальное приближение Z",
                    value=0.05,
                    format="%.4f",
                    key="z_guess_pv",
                )
            with col_step:
                step_mode = st.selectbox(
                    "Частота расчёта",
                    ["Каждый день", "Каждый 5-й день"],
                    key="z_step_mode",
                )

            # --- Автоматическая загрузка кривой ОФЗ ---
            # Загружаем кривую один раз и храним в session_state
            if "ofz_curve_loaded" not in st.session_state:
                with st.spinner("Загрузка кривой ОФЗ..."):
                    curve_df = get_ofz_zero_curve(date.today().isoformat())
                    if not curve_df.empty:
                        st.session_state.rf_nodes_table = curve_df
                        st.session_state.ofz_curve_loaded = True
                    else:
                        st.warning("Не удалось загрузить кривую ОФЗ. Используется таблица по умолчанию.")

            # Таблица денежных потоков (автоматически заполняется при выборе бумаги)
            st.write("**График денежных выплат**")
            cf_ed = st.data_editor(
                st.session_state.cf_pay_table,
                num_rows="dynamic",
                column_config={
                    "payment_date": st.column_config.DateColumn("Дата выплаты", required=True),
                    "amount_rub": st.column_config.NumberColumn("Сумма, руб", min_value=0.0, format="%.2f"),
                },
                key="cf_editor_z",
                use_container_width=True,
            )
            st.session_state.cf_pay_table = cf_ed.copy()

            # Таблица безрисковой кривой
            st.write("**Безрисковая кривая (ОФЗ)**")
            rf_ed = st.data_editor(
                st.session_state.rf_nodes_table,
                num_rows="dynamic",
                column_config={
                    "tenor_years": st.column_config.NumberColumn("Срок, лет", min_value=0.01),
                    "zero_rate": st.column_config.NumberColumn(
                        "Ставка (доля годовых)",
                        min_value=0.0,
                        max_value=2.0,
                        format="%.5f",
                    ),
                },
                key="rf_editor_z",
                use_container_width=True,
            )
            st.session_state.rf_nodes_table = rf_ed.copy()

            # --- Автоматический расчёт Z-спреда при изменении данных ---
            # Кнопка оставлена для ручного запуска, но можно запускать автоматически по условию
            if st.button("🔄 Пересчитать Z-спред", type="primary", key="run_z_pv_btn"):
                pass  # расчёт запустится ниже

            # Всегда пересчитываем, если данные готовы (можно добавить проверку на изменение)
            tenors, rates = _rf_nodes_from_df(rf_ed)
            payments = _payment_pairs_from_df(cf_ed)

            if len(tenors) < 2:
                st.error("Укажите минимум два узла безрисковой кривой.")
            elif not payments:
                st.warning("Заполните график выплат (выберите облигацию или введите вручную).")
            else:
                try:
                    rf_func = linear_zero_curve(tenors, rates)
                except ValueError as e:
                    st.error(str(e))
                else:
                    dfb = df.copy()
                    if step_mode.startswith("Каждый 5"):
                        dfb = dfb.iloc[::5].copy()

                    rows: list[tuple[date, float]] = []
                    prog = st.progress(0.0)
                    total = len(dfb)

                    for i, (_, row) in enumerate(dfb.iterrows()):
                        vd = _as_date(row["Дата"])
                        sched = cashflows_for_valuation(vd, payments)
                        if not sched:
                            rows.append((vd, float("nan")))
                            prog.progress((i + 1) / max(total, 1))
                            continue

                        close_val = row.get("CLOSE")
                        accint_val = row.get("ACCINT")
                        if pd.isna(close_val) or pd.isna(accint_val):
                            rows.append((vd, float("nan")))
                            prog.progress((i + 1) / max(total, 1))
                            continue

                        try:
                            close_float = float(close_val)
                            accint_float = float(accint_val)
                        except (ValueError, TypeError):
                            rows.append((vd, float("nan")))
                            prog.progress((i + 1) / max(total, 1))
                            continue

                        if close_float <= 0 or accint_float < 0:
                            rows.append((vd, float("nan")))
                            prog.progress((i + 1) / max(total, 1))
                            continue

                        # Эвристика: если CLOSE > 200, считаем цену в рублях
                        if close_float > 200:
                            dirty = close_float + accint_float
                        else:
                            dirty = nominal * close_float / 100.0 + accint_float

                        if dirty <= 0:
                            rows.append((vd, float("nan")))
                            prog.progress((i + 1) / max(total, 1))
                            continue

                        try:
                            z = calculate_z_spread_continuous(dirty, sched, rf_func, initial_guess=z_guess)
                            rows.append((vd, z))
                        except (RuntimeError, ValueError):
                            rows.append((vd, float("nan")))
                        prog.progress((i + 1) / max(total, 1))

                    prog.empty()
                    zpdf = pd.DataFrame(rows, columns=["Дата", "z_spread"])
                    st.session_state.z_pv_result = zpdf
                    st.session_state.last_calculated_z = zpdf["z_spread"].dropna().iloc[-1] if not zpdf["z_spread"].dropna().empty else 0.0

                    # График
                    # График с компонентами разложения
                    if not zpdf.empty:
                        # --- Подготовка данных ---
                        plot_df = zpdf.copy()
                        
                        # Эталон MOEX (пока константа, но можно расширить)
                        moex_z = None
                        if "bond_details" in st.session_state and st.session_state.bond_details:
                            z_bp = st.session_state.bond_details.get("zspread_bp")
                            if z_bp is not None:
                                try:
                                    moex_z = float(z_bp) / 10000.0
                                except:
                                    pass
                        
                        # Разложение для каждой точки (если Z-спред > 0)
                        def decomp_row(z_val):
                            if pd.isna(z_val) or z_val <= 0:
                                return {"liq": 0.0, "el": 0.0, "crp": 0.0}
                            d = decompose_z_spread(z_val, amihud, lgd=lgd)
                            return {
                                "liq": d["liquidity_premium"],
                                "el": d["expected_loss"],
                                "crp": d["credit_risk_premium"]
                            }
                        
                        decomp = plot_df["z_spread"].apply(decomp_row)
                        plot_df["Ликвидность"] = decomp.apply(lambda x: x["liq"])
                        plot_df["Ожидаемые потери"] = decomp.apply(lambda x: x["el"])
                        plot_df["Премия за риск"] = decomp.apply(lambda x: x["crp"])
                        
                        # --- Построение графика ---
                        fig_pv = go.Figure()
                        
                        # 1. Области компонент (stacked area)
                        fig_pv.add_trace(go.Scatter(
                            x=plot_df["Дата"], y=plot_df["Ликвидность"],
                            mode='none',
                            stackgroup='one',
                            name='Премия за ликвидность',
                            fillcolor='rgba(0, 104, 201, 0.6)',
                            line=dict(width=0)
                        ))
                        fig_pv.add_trace(go.Scatter(
                            x=plot_df["Дата"], y=plot_df["Ожидаемые потери"],
                            mode='none',
                            stackgroup='one',
                            name='Ожидаемые потери',
                            fillcolor='rgba(131, 201, 255, 0.6)',
                            line=dict(width=0)
                        ))
                        fig_pv.add_trace(go.Scatter(
                            x=plot_df["Дата"], y=plot_df["Премия за риск"],
                            mode='none',
                            stackgroup='one',
                            name='Премия за кредитный риск',
                            fillcolor='rgba(255, 171, 171, 0.6)',
                            line=dict(width=0)
                        ))
                        
                        # 2. Синяя линия - общий модельный Z-спред
                        fig_pv.add_trace(go.Scatter(
                            x=plot_df["Дата"], y=plot_df["z_spread"],
                            mode='lines',
                            name='Модельный Z-спред',
                            line=dict(color='blue', width=2),
                            connectgaps=False
                        ))
                        
                        # 3. Красная горизонтальная линия - эталон MOEX
                        if moex_z is not None:
                            fig_pv.add_hline(
                                y=moex_z,
                                line_dash="dash",
                                line_color="red",
                                annotation_text=f"MOEX (посл.): {moex_z:.2%}",
                                annotation_position="bottom right"
                            )
                        
                        fig_pv.update_layout(
                            title="Z-спред: модель (с разложением) vs MOEX",
                            xaxis_title="Дата",
                            yaxis_title="Z-спред (доля)",
                            yaxis_tickformat=".2%",
                            hovermode="x unified",
                            height=500,
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                        )
                        
                        st.plotly_chart(fig_pv, use_container_width=True)
                        st.caption(
                            "Синяя линия — общий модельный Z‑спред. Цветные области — его компоненты: "
                            "ликвидность, ожидаемые потери, премия за кредитный риск. "
                            "Красная пунктирная линия — последнее значение Z‑спреда по данным MOEX."
                        )
                        # --- НОВЫЙ БЛОК: ДОБАВЛЕНИЕ PD В ТАБЛИЦУ ---
                        # Вычисляем PD для каждой строки в plot_df
                        def get_pd(z_val):
                            if pd.isna(z_val) or z_val <= 0:
                                return 0.0
                            d = decompose_z_spread(z_val, amihud, lgd=lgd)
                            return d["probability_of_default"]

                        plot_df["PD (1 год)"] = plot_df["z_spread"].apply(get_pd)

                        # Отображаем таблицу с добавленным столбцом PD
                        st.dataframe(
                            plot_df[["Дата", "z_spread", "Ликвидность", "Ожидаемые потери", "Премия за риск", "PD (1 год)"]].tail(30),
                            use_container_width=True, 
                            hide_index=True
                        )

     
            # --- Разложение Z-спреда и сводка -------------------------------------------------
            st.divider()
            st.subheader("Разложение Z-спреда (последнее рассчитанное значение)")

            # Используем последний рассчитанный Z-спред или значение из слайдера как fallback
            if "last_calculated_z" in st.session_state and st.session_state.last_calculated_z > 0:
                z_for_decomp = st.session_state.last_calculated_z
            else:
                z_for_decomp = z_level

            decomposition = decompose_z_spread(z_for_decomp, amihud, lgd=lgd)

            components = [
                "Премия за ликвидность",
                "Ожидаемые потери",
                "Премия за кредитный риск",
            ]
            values = [
                decomposition["liquidity_premium"],
                decomposition["expected_loss"],
                decomposition["credit_risk_premium"],
            ]

            col1, col2 = st.columns(2)
            with col1:
                fig_pie = px.pie(
                    names=components,
                    values=[max(v, 0) for v in values],
                    title=f"Разложение Z-спреда ({z_for_decomp:.2%})",
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with col2:
                pd_one_year = decomposition["probability_of_default"]
                summary = pd.DataFrame(
                    {
                        "Метрика": [
                            "Z-спред",
                            "PD (1 год, упрощ.)",
                            "LGD",
                            "EL (компонент)",
                        ],
                        "Значение": [
                            f"{decomposition['z_spread']:.2%}",
                            f"{pd_one_year:.2%}",
                            f"{lgd:.1%}",
                            f"{decomposition['expected_loss']:.2%}",
                        ],
                    }
                )
                st.dataframe(summary, hide_index=True, use_container_width=True)

        with tab3:
            st.subheader("📉 Рыночный риск и ликвидность выпусков эмитента")

            if "detailed_table" not in st.session_state or st.session_state["detailed_table"].empty:
                st.warning("Сначала загрузите детали по выпускам (кнопка 'Загрузить детали по всем выпускам').")
            elif hist is None or hist.empty:
                st.warning("Загрузите историю котировок для выбранной бумаги (измените период или доску).")
            else:
                # --- Подготовка данных ---
                df_hist = df.copy()
                all_secids = st.session_state["detailed_table"]["SECID"].tolist()

                # Загружаем историю цен и объёмов для каждого выпуска
                @st.cache_data(ttl=3600)
                def load_history_for_issuer(secid_list, start_date, end_date, board):
                    price_dict = {}
                    volume_dict = {}
                    for sec in secid_list:
                        try:
                            hist_data = get_bond_history(
                                sec,
                                start_date=start_date.isoformat(),
                                end_date=end_date.isoformat(),
                                board=board,
                            )
                            if hist_data.empty:
                                continue
                            hist_data = hist_data.sort_index()
                            price_dict[sec] = hist_data['CLOSE']
                            volume_dict[sec] = hist_data['VOLUME']
                        except:
                            continue
                    return price_dict, volume_dict

                with st.spinner("Загрузка истории для всех выпусков..."):
                    price_dict, volume_dict = load_history_for_issuer(
                        all_secids, start_d, end_d, board
                    )

                if not price_dict:
                    st.error("Не удалось загрузить историю ни для одного выпуска.")
                else:
                    # --- 1. Рыночный риск (VaR, ES, Stress VaR) ---
                    st.markdown("### 📈 Метрики рыночного риска портфеля выпусков")

                    # Строим DataFrame доходностей (используем ffill для заполнения пропусков)
                    returns_df = pd.DataFrame({sec: price_dict[sec].pct_change() for sec in price_dict})
                    # Заполняем пропуски внутри рядов (если бумага не торговалась, считаем доходность 0)
                    returns_df = returns_df.fillna(0.0)

                    # Веса портфеля – по объёму эмиссии (из detailed_table)
                    weights = {}
                    total_issue = 0.0
                    for _, row in st.session_state["detailed_table"].iterrows():
                        sec = row["SECID"]
                        issue_str = row["Объем эмиссии, млн руб."]
                        if issue_str and issue_str != "":
                            try:
                                issue_val = float(issue_str) * 1_000_000
                            except:
                                issue_val = 0.0
                        else:
                            issue_val = 0.0
                        if sec in returns_df.columns:
                            weights[sec] = issue_val
                            total_issue += issue_val

                    if total_issue == 0:
                        st.warning("Нет данных об объёме эмиссии, веса приняты равными.")
                        weights = {sec: 1.0 for sec in returns_df.columns}
                        total_issue = len(weights)
                    else:
                        weights = {sec: w / total_issue for sec, w in weights.items() if sec in returns_df.columns}

                    # Доходность портфеля
                    portfolio_returns = pd.Series(0.0, index=returns_df.index)
                    for sec, w in weights.items():
                        if sec in returns_df.columns:
                            portfolio_returns += w * returns_df[sec]

                    # Убираем начальные нулевые доходности (если данные ещё не загружены)
                    portfolio_returns = portfolio_returns.replace(0.0, np.nan).dropna()

                    if len(portfolio_returns) < 10:
                        st.warning("Недостаточно общей истории для расчёта метрик (менее 10 наблюдений).")
                    else:
                        var_95 = np.percentile(portfolio_returns, 5)
                        var_99 = np.percentile(portfolio_returns, 1)
                        es_95 = portfolio_returns[portfolio_returns <= var_95].mean()
                        es_99 = portfolio_returns[portfolio_returns <= var_99].mean()

                        stress_window = min(252, len(portfolio_returns))
                        recent_returns = portfolio_returns.iloc[-stress_window:]
                        stress_var = np.percentile(recent_returns, 1)

                        col_r1, col_r2, col_r3 = st.columns(3)
                        with col_r1:
                            st.metric("VaR 95% (дневной)", f"{var_95:.2%}")
                            st.metric("VaR 99% (дневной)", f"{var_99:.2%}")
                        with col_r2:
                            st.metric("Expected Shortfall 95%", f"{es_95:.2%}")
                            st.metric("Expected Shortfall 99%", f"{es_99:.2%}")
                        with col_r3:
                            st.metric("Stress VaR (1%, 1 год)", f"{stress_var:.2%}")

                        fig_hist = px.histogram(
                            portfolio_returns, nbins=50,
                            title="Распределение дневных доходностей портфеля выпусков эмитента",
                            labels={"value": "Доходность", "count": "Частота"}
                        )
                        fig_hist.add_vline(x=var_95, line_dash="dash", line_color="red", annotation_text="VaR 95%")
                        fig_hist.add_vline(x=var_99, line_dash="dot", line_color="darkred", annotation_text="VaR 99%")
                        st.plotly_chart(fig_hist, use_container_width=True)

                    # --- 2. Анализ ликвидности ---
                    st.markdown("### 💧 Ликвидность выпусков (время на продажу 1 млрд руб.)")

                    # Получаем номинал для пересчёта штук в рубли
                    nominal = 1000.0  # значение по умолчанию
                    if "bond_details" in st.session_state and st.session_state.bond_details:
                        face_str = st.session_state.bond_details.get("facevalue")
                        if face_str is not None:
                            try:
                                nominal = float(face_str)
                            except:
                                pass

                    liquidity_data = []
                    for _, row in st.session_state["detailed_table"].iterrows():
                        sec = row["SECID"]
                        if sec not in volume_dict or sec not in price_dict:
                            continue
                        vol_series = volume_dict[sec]
                        price_series = price_dict[sec]
                        if len(vol_series) < 20:
                            continue

                        # Объём в рублях = штуки * (цена в % * номинал / 100)
                        # Сопоставляем по датам
                        common_idx = vol_series.index.intersection(price_series.index)
                        if len(common_idx) == 0:
                            continue
                        vol_common = vol_series.loc[common_idx]
                        price_common = price_series.loc[common_idx]
                        volume_rub = vol_common * (price_common * nominal / 100.0)

                        # Среднедневной оборот за последние 3 месяца (~60 торговых дней)
                        avg_daily_volume_rub = volume_rub.tail(60).mean()
                        daily_liquidity = avg_daily_volume_rub * 0.20
                        target_amount = 1_000_000_000  # 1 млрд руб.
                        if daily_liquidity > 0:
                            days_to_liquidate = target_amount / daily_liquidity
                        else:
                            days_to_liquidate = float('inf')

                        liquidity_data.append({
                            "SECID": sec,
                            "SHORTNAME": row.get("SHORTNAME", ""),
                            "Среднедневной оборот, руб.": f"{avg_daily_volume_rub:,.0f}",
                            "Доступная дневная ликвидность (20%), руб.": f"{daily_liquidity:,.0f}",
                            "Дней на продажу 1 млрд руб.": f"{days_to_liquidate:.1f}" if days_to_liquidate != float('inf') else ">1000"
                        })

                    if liquidity_data:
                        liq_df = pd.DataFrame(liquidity_data)
                        st.dataframe(liq_df, hide_index=True, use_container_width=True)
                        st.caption(
                            "Время на продажу рассчитано исходя из 20% среднедневного оборота за последние 3 месяца. "
                            "Значение >1000 означает крайне низкую ликвидность."
                        )
                    else:
                        st.info("Недостаточно данных об объёмах торгов для расчёта ликвидности.")


    else:
        if secid:
            # Найдём доску для выбранной бумаги из hits_df
            if not hits_df.empty:
                row_match = hits_df.loc[hits_df["SECID"].astype(str) == secid]
                if not row_match.empty:
                    primary_board = str(row_match.iloc[0].get("PRIMARY_BOARDID", "TQOB"))
                else:
                    primary_board = "TQOB"
            else:
                primary_board = "TQOB"
        else:
            primary_board = "TQOB"
