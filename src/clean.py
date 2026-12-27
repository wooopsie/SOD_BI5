"""Эталонная очистка учебного снимка Citi Bike: raw -> processed.

Запуск из корня practice_03:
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

DEFAULT_INPUT = Path("data/raw/citibike_202401_teaching_raw.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")

COORDINATE_COLUMNS = ["start_lat", "start_lng", "end_lat", "end_lng"]
STATION_ID_COLUMNS = ["start_station_id", "end_station_id"]
EXPECTED_RIDEABLE_TYPES = {"classic_bike", "electric_bike"}
EXPECTED_MEMBER_TYPES = {"member", "casual"}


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
    """Преобразует даты и координаты, не скрывая ошибки парсинга."""
    before = len(df)
    out = df.copy()

    for column in ["started_at", "ended_at"]:
        original = out[column].copy()
        parsed = pd.to_datetime(original, errors="coerce")
        bad_values = original.notna() & parsed.isna()
        if bad_values.any():
            examples = original.loc[bad_values].head(3).tolist()
            raise ValueError(f"Не удалось разобрать {column}: {examples}")
        out[column] = parsed

    for column in COORDINATE_COLUMNS:
        original = out[column].copy()
        parsed = pd.to_numeric(original, errors="coerce")
        bad_values = original.notna() & parsed.isna()
        if bad_values.any():
            examples = original.loc[bad_values].head(3).tolist()
            raise ValueError(f"Не удалось разобрать {column}: {examples}")
        out[column] = parsed

    # ID станции — идентификатор, а не количество. SYS016 и JC023 тоже валидны.
    for column in STATION_ID_COLUMNS:
        out[column] = out[column].astype("string")

    log_step(
        journal,
        "01_convert_types",
        before,
        len(out),
        "Даты -> datetime; координаты -> float; ID станций -> string; ошибки парсинга запрещены.",
    )
    return out


def drop_exact_duplicates(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Удаляет только полные повторы строк, а не любой повтор ride_id."""
    before = len(df)
    out = df.drop_duplicates().copy()
    log_step(
        journal,
        "02_drop_exact_duplicates",
        before,
        len(out),
        "Удалены полные копии строк после повторной загрузки; конфликтующие версии ride_id не скрываются.",
    )
    return out


def add_duration(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Считает длительность по исходным меткам времени."""
    before = len(df)
    out = df.copy()
    out["duration_sec"] = (out["ended_at"] - out["started_at"]).dt.total_seconds()
    out["duration_minutes"] = out["duration_sec"] / 60
    log_step(
        journal,
        "03_add_duration",
        before,
        len(out),
        "Длительность вычислена из ended_at - started_at, а не принята из внешнего источника.",
    )
    return out


def drop_impossible_durations(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Удаляет только физически невозможные длительности <= 0."""
    before = len(df)
    out = df.loc[df["duration_sec"] > 0].copy()
    log_step(
        journal,
        "04_drop_impossible_durations",
        before,
        len(out),
        "Удалены записи с ended_at <= started_at; длинные поездки этим правилом не затрагиваются.",
    )
    return out


def handle_missing_locations(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Сохраняет поездки с неизвестной геолокацией и явно помечает пропуски."""
    before = len(df)
    out = df.copy()

    for side in ["start", "end"]:
        out[f"{side}_location_missing"] = out[
            [f"{side}_station_name", f"{side}_lat", f"{side}_lng"]
        ].isna().any(axis=1)
        # unknown — понятная категория для groupby, а не выдуманное название станции.
        out[f"{side}_station_name"] = out[f"{side}_station_name"].fillna("unknown")
        # ID и координаты остаются пропусками: восстанавливать их без источника нельзя.

    out["has_complete_coordinates"] = out[COORDINATE_COLUMNS].notna().all(axis=1)

    log_step(
        journal,
        "05_handle_missing_locations",
        before,
        len(out),
        "Поездки сохранены; имена станций -> unknown, добавлены флаги; ID и координаты не импутированы.",
    )
    return out


def add_time_and_ride_features(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Добавляет признаки для ответов на городские вопросы."""
    before = len(df)
    out = df.copy()
    out["start_date"] = out["started_at"].dt.strftime("%Y-%m-%d")
    out["start_hour"] = out["started_at"].dt.hour
    out["start_weekday"] = out["started_at"].dt.day_name()
    out["is_weekend"] = out["started_at"].dt.dayofweek >= 5
    out["is_long_ride"] = out["duration_minutes"] > 24 * 60
    out["is_same_station"] = (
        out["start_station_id"].notna()
        & out["end_station_id"].notna()
        & out["start_station_id"].eq(out["end_station_id"])
    )
    log_step(
        journal,
        "06_add_time_and_ride_features",
        before,
        len(out),
        "Добавлены час/день/выходной, признаки поездки >24 ч и возврата на ту же станцию.",
    )
    return out


def add_straight_distance(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Считает расстояние по прямой в км; это не расстояние по дорогам."""
    before = len(df)
    out = df.copy()

    lat1 = np.radians(out["start_lat"].to_numpy(dtype=float))
    lon1 = np.radians(out["start_lng"].to_numpy(dtype=float))
    lat2 = np.radians(out["end_lat"].to_numpy(dtype=float))
    lon2 = np.radians(out["end_lng"].to_numpy(dtype=float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    out["straight_distance_km"] = 6371.0088 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    out.loc[~out["has_complete_coordinates"], "straight_distance_km"] = np.nan

    log_step(
        journal,
        "07_add_straight_distance",
        before,
        len(out),
        "Haversine по координатам; при пропусках расстояние остаётся NaN; дорожная сеть не моделируется.",
    )
    return out


def validate(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Проверяет инварианты, без которых результат нельзя отдавать дальше."""
    before = len(df)

    assert df["ride_id"].notna().all(), "Есть пустой ride_id"
    assert df["ride_id"].is_unique, "ride_id не уникален: нужны разбор конфликтов, а не слепое удаление"
    assert df[["started_at", "ended_at", "rideable_type", "member_casual"]].notna().all().all(), (
        "Есть пропуски в критических полях"
    )
    assert (df["duration_sec"] > 0).all(), "Есть неположительная длительность"
    assert set(df["rideable_type"]).issubset(EXPECTED_RIDEABLE_TYPES), "Неизвестный тип велосипеда"
    assert set(df["member_casual"]).issubset(EXPECTED_MEMBER_TYPES), "Неизвестный тип пользователя"

    for column in ["start_lat", "end_lat"]:
        values = df[column].dropna()
        assert values.between(40.45, 40.95).all(), f"{column}: координата вне учебного bounding box"
    for column in ["start_lng", "end_lng"]:
        values = df[column].dropna()
        assert values.between(-74.30, -73.65).all(), f"{column}: координата вне учебного bounding box"

    distances = df["straight_distance_km"].dropna()
    assert (distances >= 0).all(), "Отрицательное расстояние"

    log_step(
        journal,
        "08_validate",
        before,
        len(df),
        "Пройдены assert: ключ, критические поля, длительность, категории, координаты и расстояние.",
    )
    return df


def clean_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Запускает весь конвейер и возвращает данные + журнал."""
    journal: list[dict] = []
    clean = (
        raw.copy()
        .pipe(convert_types, journal)
        .pipe(drop_exact_duplicates, journal)
        .pipe(add_duration, journal)
        .pipe(drop_impossible_durations, journal)
        .pipe(handle_missing_locations, journal)
        .pipe(add_time_and_ride_features, journal)
        .pipe(add_straight_distance, journal)
        .pipe(validate, journal)
    )
    return clean, pd.DataFrame(journal)


def build_quality_report(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Собирает короткий отчёт, который можно сравнить после повторного запуска."""
    return {
        "input_rows": int(len(raw)),
        "output_rows": int(len(clean)),
        "exact_duplicates_removed": int(raw.duplicated().sum()),
        "ride_id_unique": bool(clean["ride_id"].is_unique),
        "critical_fields_complete": bool(
            clean[["ride_id", "started_at", "ended_at", "member_casual"]].notna().all().all()
        ),
        "start_location_missing_rows": int(clean["start_location_missing"].sum()),
        "end_location_missing_rows": int(clean["end_location_missing"].sum()),
        "incomplete_coordinate_routes": int((~clean["has_complete_coordinates"]).sum()),
        "long_rides_over_24h": int(clean["is_long_ride"].sum()),
        "duration_minutes_median": round(float(clean["duration_minutes"].median()), 3),
        "duration_minutes_max": round(float(clean["duration_minutes"].max()), 3),
        "straight_distance_available_rows": int(clean["straight_distance_km"].notna().sum()),
        "checks": [
            "ride_id_not_null_and_unique",
            "critical_fields_not_null",
            "duration_positive",
            "known_categories",
            "coordinates_within_teaching_bbox_when_present",
            "distance_nonnegative_when_present",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Очистка учебного снимка Citi Bike")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Нет входного файла: {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # dtype=str сохраняет исходные значения и не превращает ID станций в числа.
    raw = pd.read_csv(args.input, dtype=str)
    clean, journal = clean_dataframe(raw)

    clean_path = args.output_dir / "citibike_clean.csv"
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
