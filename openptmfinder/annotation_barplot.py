"""Stacked bar plots for catalogue-site annotation by iPTMnet and dbPTM.

Notebook usage
--------------
from annotation_barplot import plot_annotation_from_files

fig, counts = plot_annotation_from_files(
    "/path/to/results",
    output_svg="/path/to/results/intersection_annotation.svg",
)
fig.show()

The two input files are ``iptmnet_positions.csv`` and
``dbptm_positions.csv``.  Exact and window-only matches are mutually
exclusive because ``perhapse_in_*`` also includes exact matches.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go


DB_SPECS = {
    "iPTMnet": {
        "filename": "iptmnet_positions.csv",
        "exact": "in_iPTM",
        "window": "perhapse_in_iPTM",
    },
    "dbPTM": {
        "filename": "dbptm_positions.csv",
        "exact": "in_dbPTM",
        "window": "perhapse_in_dbPTM",
    },
}

STATUS_ORDER = ("Точное совпадение", "Только в пределах окна", "Не аннотировано")
STATUS_LABELS = {
    "Точное совпадение": "Exact site match",
    "Только в пределах окна": "Window-only match",
    "Не аннотировано": "Not annotated",
}
DB_BASE_COLORS = {"iPTMnet": "#4361ee", "dbPTM": "#2a9d8f"}
# Exact, window-only and absent evidence use progressively lighter shades of
# the SAME database color. Databases therefore remain distinguishable without
# repeating their names below every modification bar.
STATUS_LIGHTENING = {
    "Точное совпадение": 0.0,
    "Только в пределах окна": 0.45,
    "Не аннотировано": 0.82,
}


def _lighten(hex_color: str, fraction: float) -> str:
    """Blend a #RRGGBB color with white for an evidence subcategory."""
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    mixed = [round(c + (255 - c) * fraction) for c in rgb]
    return "#" + "".join(f"{c:02x}" for c in mixed)


def _truthy(series: pd.Series) -> pd.Series:
    """Interpret bools, 0/1 and CSV strings such as 'True'/'False'."""
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _deduplicate_sites(df: pd.DataFrame, db: str) -> pd.DataFrame:
    """One row per protein-position-modification, positive evidence first.

    Modification type is part of the position identity, as in the catalogue.
    For old caches without a dedicated Modification column, the class list in
    all_ptm_classes/mods is split so that a multi-modification residue still
    contributes one row per modification instead of being counted only once.
    """
    required = {"id_prot", "position_in_protein"}
    if not required <= set(df.columns):
        raise ValueError(f"{db}: отсутствуют колонки {sorted(required - set(df.columns))}")
    df = df.copy()
    df["position_in_protein"] = pd.to_numeric(
        df["position_in_protein"], errors="coerce")
    df = df.dropna(subset=["id_prot", "position_in_protein"])
    df["position_in_protein"] = df["position_in_protein"].round().astype("int64")

    class_column = next((c for c in ("Modification", "all_ptm_classes", "mods", "Mods")
                         if c in df.columns), None)
    if class_column is None:
        df["Modification"] = "Не указано"
    else:
        df["Modification"] = (df[class_column].fillna("Не указано").astype(str)
                              .str.split(";"))
        df = df.explode("Modification")
        df["Modification"] = df["Modification"].astype(str).str.strip()
        df.loc[df["Modification"].eq(""), "Modification"] = "Не указано"

    spec = DB_SPECS[db]
    signal = pd.Series(False, index=df.index)
    for column in (spec["exact"], spec["window"]):
        if column in df.columns:
            signal |= _truthy(df[column])
    return (df.assign(_annotation_signal=signal)
              .sort_values("_annotation_signal", ascending=False, kind="stable")
              .drop_duplicates(["id_prot", "position_in_protein", "Modification"],
                               keep="first")
              .drop(columns="_annotation_signal"))


def prepare_site_table(db_annotations: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Outer-join caches by protein, position AND modification type.

    Joining only by residue would again merge different PTMs and could
    transfer one modification's database evidence to another. The outer join
    keeps modification positions present in only one cache.
    """
    reduced = []
    for db, frame in db_annotations.items():
        if db not in DB_SPECS or frame is None or frame.empty:
            continue
        df = _deduplicate_sites(frame, db)
        spec = DB_SPECS[db]
        for logical, column in (("exact", spec["exact"]), ("window", spec["window"])):
            df[f"_{db}_{logical}"] = (_truthy(df[column]) if column in df.columns
                                      else False)
        columns = ["id_prot", "position_in_protein", "Modification",
                   f"_{db}_exact", f"_{db}_window"]
        reduced.append(df[columns])
    if not reduced:
        raise ValueError("Нет данных аннотации: проверьте входные CSV-файлы.")
    sites = reduced[0].copy()
    for other in reduced[1:]:
        sites = sites.merge(
            other, on=["id_prot", "position_in_protein", "Modification"],
            how="outer")
    return sites


def annotation_status_counts(db_annotations: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return one row per modification x database x mutually exclusive status.

    A multi-class site is counted once in each of its normalized PTM classes,
    but never more than once within one class and database.
    """
    sites = prepare_site_table(db_annotations)
    classes = sites["Modification"].fillna("Не указано").astype(str).str.split(";")
    sites = sites.assign(Modification=classes).explode("Modification")
    sites["Modification"] = sites["Modification"].astype(str).str.strip()
    sites = sites[sites["Modification"] != ""]
    sites = sites.drop_duplicates(["id_prot", "position_in_protein", "Modification"])

    rows = []
    for db in DB_SPECS:
        exact_col, window_col = f"_{db}_exact", f"_{db}_window"
        if exact_col not in sites.columns:
            continue
        grouped = sites.groupby("Modification", sort=False)
        for modification, part in grouped:
            # After the outer join missing DB rows are NaN; only literal True
            # is positive evidence, everything else is a confirmed non-match.
            exact = part[exact_col].eq(True)
            window = part[window_col].eq(True)
            # perhapse=True also when exact=True: window-only must subtract it.
            counts = {
                "Точное совпадение": int(exact.sum()),
                "Только в пределах окна": int((window & ~exact).sum()),
                "Не аннотировано": int((~window & ~exact).sum()),
            }
            total = len(part)
            for status in STATUS_ORDER:
                rows.append({
                    "Modification": modification,
                    "Database": db,
                    "Status": status,
                    "count": counts[status],
                    "total": total,
                    "fraction": counts[status] / total if total else 0.0,
                })
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Не удалось построить таблицу частот аннотации.")
    totals = (result.groupby(["Modification", "Database"])["count"].sum()
              .groupby("Modification").max())
    order = totals.sort_values(ascending=False).index
    result["Modification"] = pd.Categorical(
        result["Modification"], categories=order, ordered=True)
    result["Status"] = pd.Categorical(
        result["Status"], categories=STATUS_ORDER, ordered=True)
    return result.sort_values(["Modification", "Database", "Status"]).reset_index(drop=True)


def make_annotation_barplot(counts: pd.DataFrame, *, title: Optional[str] = None,
                            width: int = 1500, height: int = 620,
                            output_svg: Optional[str] = None) -> go.Figure:
    """Build 100%-stacked bars per database and native modification type.

    Only modification types appear on the x-axis. Database names are shown once
    as legend-group titles; exact, window-only and absent evidence are encoded
    by database-specific color shades and remain mutually exclusive. Percentages
    make rare modifications readable; absolute site counts remain in the hover.
    """
    fig = go.Figure()
    databases = [db for db in DB_SPECS
                 if db in set(counts["Database"].astype(str))]
    modification_order = list(dict.fromkeys(
        counts["Modification"].astype(str).tolist()))
    for db in databases:
        base_color = DB_BASE_COLORS[db]
        for status in STATUS_ORDER:
            part = counts[(counts["Database"] == db)
                          & (counts["Status"] == status)]
            if part.empty:
                continue
            label = STATUS_LABELS[status]
            fig.add_trace(go.Bar(
                x=part["Modification"].astype(str),
                y=part["fraction"] * 100,
                name=label,
                legendgroup=db,
                legendgrouptitle=dict(
                    text=db, font=dict(color=base_color, size=13)),
                offsetgroup=db,
                marker_color=_lighten(base_color, STATUS_LIGHTENING[status]),
                marker_line=dict(color=base_color, width=0.7),
                text=part["fraction"].map(
                    lambda value: f"{value:.0%}" if value >= 0.08 else ""),
                texttemplate="%{text}",
                textposition="inside",
                textfont=dict(size=11, color=("white" if status == STATUS_ORDER[0]
                                               else "#1f2937")),
                customdata=np.stack((part["count"], part["total"]), axis=-1),
                hovertemplate=(
                    f"<b>{db}</b> — %{{x}}<br>{label}: "
                    "%{customdata[0]} sites (%{y:.1f}%)"
                    "<br>Total for this modification: %{customdata[1]} sites"
                    "<extra></extra>"),
                cliponaxis=False,
            ))
    fig.update_layout(
        title=title or ("Catalogue-site annotation by database<br>"
                        "<sup>Evidence distribution for each modification and "
                        "database; hover for site counts</sup>"),
        barmode="stack",
        bargap=0.34,
        bargroupgap=0.12,
        xaxis=dict(
            title="Modification type",
            categoryorder="array", categoryarray=modification_order,
            tickangle=-30, automargin=True,
            showline=True, linecolor="#94a3b8", linewidth=1,
            showgrid=False, zeroline=False, ticks="outside",
        ),
        yaxis=dict(
            title="Sites within modification (%)", range=[0, 100],
            ticksuffix="%",
            showline=True, linecolor="#94a3b8", linewidth=1,
            showgrid=True, gridwidth=1, gridcolor="#e2e8f0",
            zeroline=False, ticks="outside",
        ),
        plot_bgcolor="white", paper_bgcolor="white",
        uniformtext_minsize=9, uniformtext_mode="hide",
        title_font=dict(size=16),
        font=dict(family="Segoe UI, Arial, sans-serif", size=12, color="#334155"),
        legend=dict(title="Database and evidence", orientation="v",
                    y=1.0, x=1.01, xanchor="left", yanchor="top",
                    tracegroupgap=12),
        height=height, width=width,
        margin=dict(t=105, b=145, l=75, r=195),
    )
    if output_svg:
        fig.write_image(output_svg)
    return fig


def plot_annotation_from_files(output_dir: str, *, iptmnet_path: Optional[str] = None,
                               dbptm_path: Optional[str] = None,
                               output_svg: Optional[str] = None,
                               width: int = 1500, height: int = 1000):
    """Read the annotation caches and return ``(figure, count_table)``.

    At least one of the two CSV files must exist.  A site absent from one
    cache is counted as not annotated in that database.
    """
    paths = {
        "iPTMnet": iptmnet_path or os.path.join(output_dir, "iptmnet_positions.csv"),
        "dbPTM": dbptm_path or os.path.join(output_dir, "dbptm_positions.csv"),
    }
    annotations = {}
    for db, path in paths.items():
        if os.path.isfile(path):
            annotations[db] = pd.read_csv(path, low_memory=False)
    if not annotations:
        raise FileNotFoundError(
            f"Не найдены iptmnet_positions.csv и dbptm_positions.csv в {output_dir}")
    counts = annotation_status_counts(annotations)
    fig = make_annotation_barplot(counts, width=width, height=height,
                                  output_svg=output_svg)
    return fig, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="Каталог с iptmnet/dbptm_positions.csv")
    parser.add_argument("--iptmnet", dest="iptmnet_path")
    parser.add_argument("--dbptm", dest="dbptm_path")
    parser.add_argument("--svg", dest="output_svg")
    args = parser.parse_args()
    plot_annotation_from_files(
        args.output_dir, iptmnet_path=args.iptmnet_path,
        dbptm_path=args.dbptm_path, output_svg=args.output_svg)


if __name__ == "__main__":
    main()
