"""Воспроизводимая очистка снимка Top_Rated_Movies: raw -> processed.

Запуск из корня проекта:
    python src/clean.py

Сырые данные не редактируются вручную. Скрипт создаёт очищенный CSV,
журнал правил и машиночитаемый отчёт о качестве в data/processed/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_INPUT = Path("data/raw/Top_Rated_Movies.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")

CRITICAL_COLUMNS = [
    "id",
    "title",
    "vote_average",
    "vote_count",
    "release_date",
    "popularity",
]
NUMERIC_COLUMNS = ["vote_average", "vote_count", "popularity"]


def log_step(
    journal: list[dict],
    step: str,
    before: int,
    after: int,
    decision: str,
) -> None:
    """Добавляет одну строку в журнал очистки."""
    journal.append(
        {
            "step": step,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": before - after,
            "decision": decision,
        }
    )


def convert_types(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Преобразует даты и числа, не скрывая ошибки парсинга; ID и title -> string."""
    before = len(df)
    out = df.copy()

    # Технический столбец индекса из CSV-экспорта
    if "Unnamed: 0" in out.columns:
        out = out.drop(columns=["Unnamed: 0"])

    missing_cols = [col for col in CRITICAL_COLUMNS if col not in out.columns]
    if missing_cols:
        raise ValueError(f"Нет обязательных колонок: {missing_cols}")

    # id и title — идентификаторы/текст, а не числа
    out["id"] = out["id"].astype("string").str.strip()
    out["title"] = out["title"].astype("string").str.strip()

    # Числовые поля
    for column in NUMERIC_COLUMNS:
        original = out[column].copy()
        parsed = pd.to_numeric(original, errors="coerce")
        bad_values = original.notna() & parsed.isna()
        if bad_values.any():
            examples = original.loc[bad_values].head(3).tolist()
            raise ValueError(f"Не удалось разобрать {column}: {examples}")
        out[column] = parsed

    # Дата релиза
    original = out["release_date"].copy()
    parsed = pd.to_datetime(original, errors="coerce")
    bad_values = original.notna() & parsed.isna()
    if bad_values.any():
        examples = original.loc[bad_values].head(3).tolist()
        raise ValueError(f"Не удалось разобрать release_date: {examples}")
    out["release_date"] = parsed

    log_step(
        journal,
        "01_convert_types",
        before,
        len(out),
        "Удалён Unnamed: 0; id/title -> string; vote_average/vote_count/popularity -> float; "
        "release_date -> datetime; ошибки парсинга не скрываются.",
    )
    return out


def drop_exact_duplicates(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Удаляет только полные копии строк."""
    before = len(df)
    out = df.drop_duplicates().copy()
    log_step(
        journal,
        "02_drop_exact_duplicates",
        before,
        len(out),
        "Удалены только полные копии строк; конфликтующие версии id не скрываются.",
    )
    return out


def resolve_conflicting_ids(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Разрешает дубли бизнес-ключа id: оставляет версию с max vote_count, затем max popularity."""
    before = len(df)
    out = df.copy()

    dup_mask = out["id"].notna() & out["id"].duplicated(keep=False)
    conflict_ids = sorted(out.loc[dup_mask, "id"].dropna().unique().tolist())

    if conflict_ids:
        out["_orig_order"] = np.arange(len(out))
        out = out.sort_values(
            by=["vote_count", "popularity", "_orig_order"],
            ascending=[False, False, True],
            na_position="last",
        )
        out = (
            out.drop_duplicates(subset=["id"], keep="first")
            .drop(columns=["_orig_order"])
            .sort_index()
        )
        decision = (
            f"Разрешены конфликтующие id ({len(conflict_ids)} шт., примеры: {conflict_ids[:5]}): "
            "оставлена версия с максимальным vote_count, затем с максимальной popularity."
        )
    else:
        decision = "Конфликтующих повторов id не найдено."

    log_step(journal, "03_resolve_conflicting_ids", before, len(out), decision)
    return out


def handle_missing_and_domain(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Удаляет строки без критичных полей и невозможные значения; редкие выбросы помечает."""
    before = len(df)
    out = df.copy()

    # Флаги пропусков до удаления (для прозрачности отчёта)
    for col in CRITICAL_COLUMNS:
        out[f"{col}_missing"] = out[col].isna()

    # Удаляем строки с пропусками в полях, нужных для ответа на вопрос проекта
    out = out.dropna(subset=CRITICAL_COLUMNS).copy()

    # Невозможные значения по предметной области
    impossible = (
        (out["vote_average"] < 0)
        | (out["vote_average"] > 10)
        | (out["vote_count"] < 0)
        | (out["popularity"] < 0)
    )
    out = out.loc[~impossible].copy()

    # Редкие, но возможные выбросы не удаляем, а явно помечаем
    out["is_high_popularity_outlier"] = out["popularity"] > 200

    log_step(
        journal,
        "04_missing_and_domain",
        before,
        len(out),
        "Удалены строки без критичных полей и с невозможными значениями "
        "(vote_average вне [0,10], отрицательные vote_count/popularity); "
        "выбросы popularity > 200 сохранены и помечены флагом.",
    )
    return out


def add_features(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Добавляет производные признаки для вопроса о популярности, рейтинге и голосах."""
    before = len(df)
    out = df.copy()

    out["release_year"] = out["release_date"].dt.year.astype("Int64")
    out["release_decade"] = (out["release_year"] // 10 * 10).astype("Int64")
    out["log_popularity"] = np.log1p(out["popularity"])

    rating_threshold = out["vote_average"].quantile(0.90)
    votes_threshold = out["vote_count"].quantile(0.90)

    out["is_high_rated"] = out["vote_average"] >= rating_threshold
    out["is_high_votes"] = out["vote_count"] >= votes_threshold

    log_step(
        journal,
        "05_add_features",
        before,
        len(out),
        f"Добавлены release_year, release_decade, log_popularity, is_high_rated, is_high_votes "
        f"(порог рейтинга = {rating_threshold:.3f}, порог голосов = {votes_threshold:.1f}).",
    )
    return out


def validate(df: pd.DataFrame, journal: list[dict], raw_rows: int) -> pd.DataFrame:
    """Проверяет инварианты, без которых результат нельзя отдавать дальше."""
    before = len(df)

    assert df["id"].notna().all(), "Есть пустой id"
    assert df["id"].is_unique, "id не уникален после разрешения конфликтов"
    assert df[CRITICAL_COLUMNS].notna().all().all(), "Есть пропуски в критичных полях"

    assert df["vote_average"].between(0, 10).all(), "vote_average вне диапазона [0, 10]"
    assert (df["vote_count"] >= 0).all(), "Отрицательный vote_count"
    assert (df["popularity"] >= 0).all(), "Отрицательная popularity"

    years = df["release_date"].dt.year
    assert years.between(1888, 2030).all(), "Год релиза вне обоснованного диапазона 1888–2030"

    assert len(df) > 0, "Результат пуст"
    assert len(df) / raw_rows >= 0.90, "После очистки потеряно более 10% строк"

    log_step(
        journal,
        "06_validate",
        before,
        len(df),
        "Пройдены assert: уникальность id, полнота критичных полей, диапазоны рейтинга/голосов/популярности, "
        "годы 1888–2030 и сохранение >= 90% строк.",
    )
    return df


def clean_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Запускает весь конвейер и возвращает данные + журнал."""
    raw_rows = len(raw)
    journal: list[dict] = []
    clean = (
        raw.copy()
        .pipe(convert_types, journal)
        .pipe(drop_exact_duplicates, journal)
        .pipe(resolve_conflicting_ids, journal)
        .pipe(handle_missing_and_domain, journal)
        .pipe(add_features, journal)
        .pipe(validate, journal, raw_rows)
    )
    return clean, pd.DataFrame(journal)


def build_quality_report(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Собирает короткий отчёт, который можно сравнить после повторного запуска."""
    return {
        "input_rows": int(len(raw)),
        "output_rows": int(len(clean)),
        "exact_duplicates_removed": int(raw.duplicated().sum()),
        "conflicting_ids_before_cleaning": int(
            raw.loc[raw["id"].duplicated(keep=False), "id"].nunique()
        ),
        "id_unique": bool(clean["id"].is_unique),
        "critical_fields_complete": bool(clean[CRITICAL_COLUMNS].notna().all().all()),
        "high_popularity_outliers_flagged": int(clean["is_high_popularity_outlier"].sum()),
        "high_rated_rows": int(clean["is_high_rated"].sum()),
        "high_votes_rows": int(clean["is_high_votes"].sum()),
        "checks": [
            "id_not_null_and_unique",
            "critical_fields_not_null",
            "vote_average_in_0_10",
            "vote_count_and_popularity_nonnegative",
            "release_year_in_1888_2030",
            "retained_at_least_90_percent_rows",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Очистка снимка Top_Rated_Movies")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Нет входного файла: {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # dtype=str сохраняет исходные значения и не портит id/даты при чтении
    raw = pd.read_csv(args.input, dtype=str)
    clean, journal = clean_dataframe(raw)

    clean_path = args.output_dir / "movies_clean.csv"
    journal_path = args.output_dir / "cleaning_journal.csv"
    report_path = args.output_dir / "quality_report.json"

    clean.to_csv(clean_path, index=False)
    journal.to_csv(journal_path, index=False)
    report = build_quality_report(raw, clean)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(journal.to_string(index=False))
    print("\nПроверки пройдены.")
    print(f"Строк: {len(raw):,} -> {len(clean):,}")
    print(f"Очищенные данные: {clean_path}")
    print(f"Журнал очистки:   {journal_path}")
    print(f"Отчёт о качестве: {report_path}")


if __name__ == "__main__":
    main()