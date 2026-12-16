import argparse
import logging
import math
import sys
from pathlib import Path

# Add project root to sys.path if not present
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
_logger = logging.getLogger(__name__)
logging.getLogger("kaleido").setLevel(logging.ERROR)
logging.getLogger("choreographer").setLevel(logging.ERROR)


# Architecture family styling for cross-model comparison plots
FAMILY_CONFIG: list[tuple[str, tuple[str, ...], list[str]]] = [
    (
        "ResNet / ResNeXt",
        ("resnet", "resnext"),
        ["#1f77b4", "#4a90d9", "#0b4f8c", "#7cb5ec"],
    ),
    (
        "ConvNeXt",
        ("convnext",),
        ["#d62728", "#e85d5d", "#a50f15", "#fb6a4a", "#fcae91", "#67000d"],
    ),
    (
        "SigLIP",
        ("vit_so400m_patch14_siglip",),
        ["#e377c2", "#f7b6d2", "#c51b8a"],
    ),
    (
        "V-JEPA",
        ("vjepa",),
        ["#8c564b", "#c49c94", "#543005"],
    ),
    (
        "ViT (CLIP)",
        ("vit_",),
        ["#2ca02c", "#5ec962", "#006d2c", "#74c476"],
    ),
    (
        "DeiT3",
        ("deit3",),
        ["#ff7f0e", "#fdae6b", "#d94801", "#fd8d3c"],
    ),
    (
        "FocalNet",
        ("focalnet",),
        ["#9467bd", "#c5b0d5", "#6a3d9a"],
    ),
    (
        "Swin",
        ("swin",),
        ["#17becf", "#41b6c4", "#0c7c89", "#7fcdbb"],
    ),
]

LINE_DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
MARKER_SYMBOLS = ["circle", "square", "diamond", "triangle-up", "cross", "x"]


def classify_model_family(model_name: str) -> str:
    lower = model_name.lower()
    for family, prefixes, _ in FAMILY_CONFIG:
        if any(lower.startswith(p) for p in prefixes):
            return family
    return "Other"


def short_model_name(model_name: str) -> str:
    """Shorten verbose timm names slightly for cleaner plot legends."""
    replacements = [
        (".openai_ft_in12k_in1k", ".openai"),
        (".laion2b_ft_in12k_in1k", ".laion2b"),
        (".clip_laion2b_augreg_ft_in1k_384", ".clip_384"),
        (".clip_laion2b_augreg_ft_in1k", ".clip"),
        (".fb_swsl_ig1b_ft_in1k", ".swsl"),
        (".fb_in22k_ft_in1k", ".in22k"),
        (".ms_in22k_ft_in1k", ".in22k"),
        (".fb_in1k", ".in1k"),
        (".ms_in1k", ".in1k"),
        (".gluon_in1k", ".gluon"),
        ("_patch16_224", "_p16"),
        ("_patch14_clip_224", "_p14"),
        ("_patch16_clip_224", "_p16"),
        ("_patch4_window7_224", ""),
        ("_window12to16_192to256", ""),
        ("vit_so400m_patch14_siglip_378.v2_webli", "siglip2_so400m_378"),
        ("vjepa2_1_vit_large_384", "vjepa2.1_vit_l_384"),
        ("vjepa2_1_vit_base_384", "vjepa2.1_vit_b_384"),
    ]
    out = model_name
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def build_model_styles(model_names: list[str]) -> dict[str, dict]:
    """Assign consistent family-grouped color, dash, and marker per model."""
    family_order = [f for f, _, _ in FAMILY_CONFIG] + ["Other"]
    family_palettes = {f: cols for f, _, cols in FAMILY_CONFIG}
    family_palettes["Other"] = ["#7f7f7f", "#525252", "#969696"]

    by_family: dict[str, list[str]] = {f: [] for f in family_order}
    for m in sorted(model_names):
        by_family[classify_model_family(m)].append(m)

    styles: dict[str, dict] = {}
    for family in family_order:
        palette = family_palettes[family]
        for idx, m in enumerate(by_family[family]):
            styles[m] = {
                "family": family,
                "label": short_model_name(m),
                "color": palette[idx % len(palette)],
                "dash": LINE_DASHES[idx % len(LINE_DASHES)],
                "symbol": MARKER_SYMBOLS[idx % len(MARKER_SYMBOLS)],
            }
    return styles


def ordered_models(model_names: list[str]) -> list[str]:
    family_rank = {f: i for i, (f, _, _) in enumerate(FAMILY_CONFIG)}
    return sorted(
        model_names,
        key=lambda m: (family_rank.get(classify_model_family(m), 99), m),
    )


def fmt_num(val: float | int) -> str:
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def apply_standard_axes(fig: go.Figure, y_range: list[float] | None = None):
    if y_range is None:
        y_range = [-0.03, 1.05]
    fig.update_layout(template="plotly_white")
    fig.update_xaxes(
        showline=True, linewidth=1, linecolor="black", mirror=True, showgrid=False
    )
    fig.update_yaxes(
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=True,
        range=y_range,
        gridcolor="rgba(0,0,0,0.08)",
    )


def load_experiment_predictions(
    exp_dir: Path, unmapped_mode: str
) -> dict[str, pl.DataFrame]:
    """Load predictions_<unmapped_mode>.csv for every model folder in an experiment."""
    preds: dict[str, pl.DataFrame] = {}
    for model_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        csv_path = model_dir / f"predictions_{unmapped_mode}.csv"
        if csv_path.exists():
            preds[model_dir.name] = pl.read_csv(csv_path)
    return preds


def detect_experiment_kind(df: pl.DataFrame) -> str:
    cols = set(df.columns)
    if "OutlineMode" in cols:
        n_dist = df["OutlineDistance"].n_unique()
        n_scale = df["OutlineScale"].n_unique()
        if n_dist > 1 and n_scale > 1:
            return "outline_dist_scale"
        if n_dist > 1:
            return "outline_dist"
        return "outline_scale"
    if "TextureMode" in cols:
        if df["TextureMode"].n_unique() > 1:
            return "texture_mode_spacing"
        if df["TextureScale"].n_unique() > 1:
            return "texture_scale"
        return "texture_spacing"
    if "FG_TextureMode" in cols and "BG_TextureMode" in cols:
        n_fg_ang = df["FG_TextureAngle"].n_unique()
        n_bg_ang = df["BG_TextureAngle"].n_unique()
        if n_fg_ang > 1 or n_bg_ang > 1:
            return "composite_angles"
        return "composite_letters"
    raise ValueError(f"Unrecognized prediction schema with columns: {df.columns}")


# ---------------------------------------------------------------------------
# Per-experiment aggregation & figure builders
# ---------------------------------------------------------------------------


def _deduplicate_baseline(df: pl.DataFrame, mode_col: str, baseline_mode: str) -> pl.DataFrame:
    """Deduplicate baseline rows (e.g., solid/flat) repeated identically across spacing/distance."""
    baseline = df.filter(pl.col(mode_col) == baseline_mode).unique(
        subset=["Path"], keep="first", maintain_order=True
    )
    non_baseline = df.filter(pl.col(mode_col) != baseline_mode)
    return pl.concat([baseline, non_baseline], how="vertical")


def summarize_outline_dist(df: pl.DataFrame) -> tuple[pl.DataFrame, list[str], str]:
    """dotted-line-drawings: solid baseline + dotted across OutlineDistance."""
    dedup = _deduplicate_baseline(df, "OutlineMode", "solid")
    scale_vals = sorted(dedup["OutlineScale"].unique().to_list())
    scale_note = f"scale={fmt_num(scale_vals[0])}" if len(scale_vals) == 1 else ""

    distances = sorted(
        dedup.filter(pl.col("OutlineMode") != "solid")["OutlineDistance"].unique().to_list()
    )
    modes = sorted(m for m in dedup["OutlineMode"].unique().to_list() if m != "solid")
    non_solid_mode = modes[0] if len(modes) == 1 else "manipulated"

    dedup = dedup.with_columns(
        pl.when(pl.col("OutlineMode") == "solid")
        .then(pl.lit("solid"))
        .otherwise(
            pl.col("OutlineDistance").map_elements(
                lambda d: f"d={fmt_num(d)}", return_dtype=pl.String
            )
        )
        .alias("Difficulty"),
        pl.when(pl.col("OutlineMode") == "solid")
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("OutlineDistance").cast(pl.Float64))
        .alias("OutlineDistance"),
    )

    x_order = (["solid"] if "solid" in dedup["OutlineMode"].to_list() else []) + [
        f"d={fmt_num(d)}" for d in distances
    ]
    order_map = {lbl: idx for idx, lbl in enumerate(x_order)}

    summary = (
        dedup.group_by(["Difficulty", "OutlineMode", "OutlineDistance", "OutlineScale"])
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .with_columns(
            pl.col("Difficulty")
            .replace_strict(order_map, default=999)
            .alias("_order")
        )
        .sort("_order")
        .drop("_order")
    )
    x_label = f"Outline Distance ({non_solid_mode}, {scale_note})" if scale_note else "Outline Distance"
    return summary, x_order, x_label


def summarize_outline_dist_scale(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, list[str], list[float]]:
    """segmented: solid baseline + dashed across OutlineDistance and OutlineScale."""
    dedup = _deduplicate_baseline(df, "OutlineMode", "solid")
    scales = sorted(dedup["OutlineScale"].unique().to_list())
    distances = sorted(
        dedup.filter(pl.col("OutlineMode") != "solid")["OutlineDistance"].unique().to_list()
    )

    dedup = dedup.with_columns(
        pl.when(pl.col("OutlineMode") == "solid")
        .then(pl.lit("solid"))
        .otherwise(
            pl.col("OutlineDistance").map_elements(
                lambda d: f"d={fmt_num(d)}", return_dtype=pl.String
            )
        )
        .alias("Difficulty"),
        pl.when(pl.col("OutlineMode") == "solid")
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("OutlineDistance").cast(pl.Float64))
        .alias("OutlineDistance"),
    )

    x_order = (["solid"] if "solid" in dedup["OutlineMode"].to_list() else []) + [
        f"d={fmt_num(d)}" for d in distances
    ]
    order_map = {lbl: idx for idx, lbl in enumerate(x_order)}

    summary = (
        dedup.group_by(["OutlineScale", "Difficulty", "OutlineMode", "OutlineDistance"])
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .with_columns(
            pl.col("Difficulty")
            .replace_strict(order_map, default=999)
            .alias("_order")
        )
        .sort(["OutlineScale", "_order"])
        .drop("_order")
    )
    return summary, x_order, scales


def summarize_single_numeric(
    df: pl.DataFrame, col: str, prefix: str = ""
) -> tuple[pl.DataFrame, list[str]]:
    """navon-outlines (OutlineScale), navon-shapes (TextureScale), or single-mode spacing."""
    vals = sorted(df[col].unique().to_list())
    x_order = [f"{prefix}{fmt_num(v)}" for v in vals]

    summary = (
        df.group_by(col)
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .sort(col)
        .with_columns(
            pl.col(col)
            .map_elements(lambda v: f"{prefix}{fmt_num(v)}", return_dtype=pl.String)
            .alias("Difficulty")
        )
        .select(["Difficulty", col, "Accuracy", "SampleCount"])
    )
    return summary, x_order


def summarize_texture_mode_spacing(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, list[str], list[str]]:
    """textured: flat deduplicated baseline + each TextureMode across TextureSpacing."""
    dedup = _deduplicate_baseline(df, "TextureMode", "flat")
    spacings = sorted(
        dedup.filter(pl.col("TextureMode") != "flat")["TextureSpacing"].unique().to_list()
    )
    modes = sorted(m for m in dedup["TextureMode"].unique().to_list() if m != "flat")

    dedup = dedup.with_columns(
        pl.when(pl.col("TextureMode") == "flat")
        .then(pl.lit("flat"))
        .otherwise(
            pl.col("TextureSpacing").map_elements(
                lambda s: f"s={fmt_num(s)}", return_dtype=pl.String
            )
        )
        .alias("Difficulty"),
        pl.when(pl.col("TextureMode") == "flat")
        .then(pl.lit(None, dtype=pl.Int64))
        .otherwise(pl.col("TextureSpacing").cast(pl.Int64))
        .alias("TextureSpacing"),
    )

    x_order = (["flat"] if "flat" in dedup["TextureMode"].to_list() else []) + [
        f"s={fmt_num(s)}" for s in spacings
    ]
    order_map = {lbl: idx for idx, lbl in enumerate(x_order)}

    summary = (
        dedup.group_by(["TextureMode", "Difficulty", "TextureSpacing"])
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .with_columns(
            pl.col("Difficulty")
            .replace_strict(order_map, default=999)
            .alias("_order")
        )
        .sort(["TextureMode", "_order"])
        .drop("_order")
    )
    return summary, x_order, modes


def summarize_composite_angles(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str], list[float], list[float]]:
    """composite-lines: returns (angle_diff_summary, angle_matrix_summary, diff_order, fg_angles, bg_angles)."""
    with_diff = df.with_columns(
        (pl.col("FG_TextureAngle") - pl.col("BG_TextureAngle"))
        .abs()
        .alias("AngleDiff")
    )
    diffs = sorted(with_diff["AngleDiff"].unique().to_list())
    diff_order = [f"{fmt_num(d)}°" for d in diffs]

    diff_summary = (
        with_diff.group_by("AngleDiff")
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .sort("AngleDiff")
        .with_columns(
            pl.col("AngleDiff")
            .map_elements(lambda d: f"{fmt_num(d)}°", return_dtype=pl.String)
            .alias("Difficulty")
        )
        .select(["Difficulty", "AngleDiff", "Accuracy", "SampleCount"])
    )

    fg_angles = sorted(with_diff["FG_TextureAngle"].unique().to_list())
    bg_angles = sorted(with_diff["BG_TextureAngle"].unique().to_list())
    matrix_summary = (
        with_diff.group_by(["FG_TextureAngle", "BG_TextureAngle", "AngleDiff"])
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .sort(["FG_TextureAngle", "BG_TextureAngle"])
    )
    return diff_summary, matrix_summary, diff_order, fg_angles, bg_angles


def summarize_composite_letters(df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """composite-letters: FG / BG letter combinations."""
    with_pair = df.with_columns(
        pl.concat_str(
            [pl.col("FG_TextureText"), pl.lit(" / "), pl.col("BG_TextureText")]
        ).alias("Difficulty")
    )
    summary = (
        with_pair.group_by(["Difficulty", "FG_TextureText", "BG_TextureText"])
        .agg(
            pl.col("Correct").mean().alias("Accuracy"),
            pl.col("Correct").count().alias("SampleCount"),
        )
        .sort(["BG_TextureText", "FG_TextureText"])
    )
    x_order = summary["Difficulty"].to_list()
    return summary, x_order


# ---------------------------------------------------------------------------
# Plot builders
# ---------------------------------------------------------------------------


def make_per_model_line_fig(
    summary: pl.DataFrame,
    x_order: list[str],
    title: str,
    x_label: str,
    as_bar: bool = False,
) -> go.Figure:
    lookup = dict(zip(summary["Difficulty"].to_list(), summary["Accuracy"].to_list()))
    xs = [x for x in x_order if x in lookup]
    ys = [lookup[x] for x in xs]

    fig = go.Figure()
    if as_bar:
        fig.add_trace(
            go.Bar(
                x=xs,
                y=ys,
                text=[f"{y * 100:.1f}%" for y in ys],
                textposition="outside",
                marker_color="#1f77b4",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers+text",
                text=[f"{y * 100:.1f}%" for y in ys],
                textposition="top center",
                line=dict(color="#1f77b4", width=2.5),
                marker=dict(size=8),
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title=x_label,
        yaxis_title="Accuracy",
        width=700,
        height=450,
        margin=dict(l=65, r=35, t=65, b=60),
    )
    apply_standard_axes(fig)
    fig.update_xaxes(categoryorder="array", categoryarray=x_order)
    return fig


def make_per_model_segmented_fig(
    summary: pl.DataFrame, x_order: list[str], scales: list[float], title: str
) -> go.Figure:
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig = go.Figure()
    for idx, sc in enumerate(scales):
        sub = summary.filter(pl.col("OutlineScale") == sc)
        lookup = dict(zip(sub["Difficulty"].to_list(), sub["Accuracy"].to_list()))
        xs = [x for x in x_order if x in lookup]
        ys = [lookup[x] for x in xs]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"Scale {fmt_num(sc)}",
                line=dict(color=colors[idx % len(colors)], width=2.5),
                marker=dict(size=8),
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Outline Distance (solid baseline vs dashed)",
        yaxis_title="Accuracy",
        legend_title_text="Outline Scale",
        width=760,
        height=460,
        margin=dict(l=65, r=40, t=65, b=60),
    )
    apply_standard_axes(fig)
    fig.update_xaxes(categoryorder="array", categoryarray=x_order)
    return fig


def make_per_model_textured_fig(
    summary: pl.DataFrame, x_order: list[str], modes: list[str], title: str
) -> go.Figure:
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    flat_rows = summary.filter(pl.col("TextureMode") == "flat")
    flat_acc = flat_rows["Accuracy"][0] if len(flat_rows) > 0 else None

    fig = go.Figure()
    for idx, mode in enumerate(modes):
        sub = summary.filter(pl.col("TextureMode") == mode)
        lookup = dict(zip(sub["Difficulty"].to_list(), sub["Accuracy"].to_list()))
        if flat_acc is not None:
            lookup["flat"] = flat_acc
        xs = [x for x in x_order if x in lookup]
        ys = [lookup[x] for x in xs]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=mode,
                line=dict(color=colors[idx % len(colors)], width=2.5),
                marker=dict(size=8),
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Texture Spacing (flat = solid silhouette baseline)",
        yaxis_title="Accuracy",
        legend_title_text="Texture Mode",
        width=760,
        height=460,
        margin=dict(l=65, r=40, t=65, b=60),
    )
    apply_standard_axes(fig)
    fig.update_xaxes(categoryorder="array", categoryarray=x_order)
    return fig


def make_per_model_angle_heatmap(
    matrix_summary: pl.DataFrame,
    fg_angles: list[float],
    bg_angles: list[float],
    title: str,
) -> go.Figure:
    lookup = {
        (row["FG_TextureAngle"], row["BG_TextureAngle"]): row["Accuracy"]
        for row in matrix_summary.iter_rows(named=True)
    }
    z = [[lookup.get((fg, bg), float("nan")) for bg in bg_angles] for fg in fg_angles]
    text = [[f"{v * 100:.1f}%" for v in row] for row in z]
    fg_labels = [f"{fmt_num(a)}°" for a in fg_angles]
    bg_labels = [f"{fmt_num(a)}°" for a in bg_angles]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=bg_labels,
            y=fg_labels,
            zmin=0.0,
            zmax=1.0,
            colorscale="Viridis",
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorbar=dict(title="Accuracy"),
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=14)),
        xaxis_title="Background Line Angle",
        yaxis_title="Foreground Line Angle",
        template="plotly_white",
        width=640,
        height=580,
        margin=dict(l=70, r=60, t=85, b=65),
    )
    fig.update_xaxes(showline=True, linewidth=1, linecolor="black", mirror=True)
    fig.update_yaxes(showline=True, linewidth=1, linecolor="black", mirror=True)
    return fig


def make_cross_model_single_panel_fig(
    per_model_summaries: dict[str, pl.DataFrame],
    x_order: list[str],
    title: str,
    x_label: str,
    styles: dict[str, dict],
) -> go.Figure:
    fig = go.Figure()
    seen_families: set[str] = set()

    for model_name in ordered_models(list(per_model_summaries.keys())):
        st = styles[model_name]
        df = per_model_summaries[model_name]
        lookup = dict(zip(df["Difficulty"].to_list(), df["Accuracy"].to_list()))
        xs = [x for x in x_order if x in lookup]
        ys = [lookup[x] for x in xs]

        show_group_title = st["family"] not in seen_families
        seen_families.add(st["family"])

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=st["label"],
                legendgroup=st["family"],
                legendgrouptitle_text=st["family"] if show_group_title else None,
                line=dict(color=st["color"], width=2, dash=st["dash"]),
                marker=dict(symbol=st["symbol"], size=7),
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.42, xanchor="center"),
        xaxis_title=x_label,
        yaxis_title="Accuracy",
        width=1150,
        height=740,
        legend=dict(
            font=dict(size=10),
            tracegroupgap=6,
            x=1.02,
            y=1.0,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(l=65, r=270, t=65, b=65),
    )
    apply_standard_axes(fig)
    fig.update_xaxes(categoryorder="array", categoryarray=x_order)
    return fig


def make_cross_model_faceted_fig(
    per_model_summaries: dict[str, pl.DataFrame],
    facet_col: str,
    facet_values: list,
    facet_titles: list[str],
    x_order: list[str],
    title: str,
    x_label: str,
    styles: dict[str, dict],
    baseline_mode: str | None = None,
    max_cols: int = 3,
) -> go.Figure:
    n_panels = len(facet_values)
    ncols = min(max_cols, n_panels)
    nrows = math.ceil(n_panels / ncols)

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=facet_titles,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        vertical_spacing=0.14,
    )

    seen_models: set[str] = set()
    seen_families: set[str] = set()
    models_sorted = ordered_models(list(per_model_summaries.keys()))

    for p_idx, f_val in enumerate(facet_values):
        row, col = (p_idx // ncols) + 1, (p_idx % ncols) + 1
        for model_name in models_sorted:
            st = styles[model_name]
            df = per_model_summaries[model_name]
            sub = df.filter(pl.col(facet_col) == f_val)
            lookup = dict(zip(sub["Difficulty"].to_list(), sub["Accuracy"].to_list()))

            if baseline_mode is not None:
                b_rows = df.filter(pl.col(facet_col) == baseline_mode)
                if len(b_rows) > 0:
                    lookup[baseline_mode] = b_rows["Accuracy"][0]

            xs = [x for x in x_order if x in lookup]
            ys = [lookup[x] for x in xs]

            show_legend = model_name not in seen_models
            show_group_title = show_legend and (st["family"] not in seen_families)
            if show_legend:
                seen_models.add(model_name)
                seen_families.add(st["family"])

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=st["label"],
                    legendgroup=st["family"],
                    legendgrouptitle_text=st["family"] if show_group_title else None,
                    showlegend=show_legend,
                    line=dict(color=st["color"], width=1.8, dash=st["dash"]),
                    marker=dict(symbol=st["symbol"], size=6),
                ),
                row=row,
                col=col,
            )

    fig.update_layout(
        title=dict(text=title, x=0.42, xanchor="center"),
        width=max(1150, 380 * ncols + 270),
        height=max(760, 340 * nrows + 110),
        legend=dict(
            font=dict(size=10),
            tracegroupgap=6,
            x=1.02,
            y=1.0,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(l=65, r=270, t=80, b=65),
    )
    apply_standard_axes(fig)
    fig.update_xaxes(categoryorder="array", categoryarray=x_order)
    for r in range(1, nrows + 1):
        fig.update_yaxes(title_text="Accuracy", row=r, col=1)
    for c in range(1, ncols + 1):
        fig.update_xaxes(title_text=x_label, row=nrows, col=c)
    return fig


def make_cross_model_angle_heatmap_grid(
    per_model_matrices: dict[str, pl.DataFrame],
    fg_angles: list[float],
    bg_angles: list[float],
    title: str,
) -> go.Figure:
    models_sorted = ordered_models(list(per_model_matrices.keys()))

    # Compute mean matrix across all models as first panel
    combined = pl.concat(list(per_model_matrices.values()), how="vertical")
    mean_matrix = (
        combined.group_by(["FG_TextureAngle", "BG_TextureAngle"])
        .agg(pl.col("Accuracy").mean().alias("Accuracy"))
        .sort(["FG_TextureAngle", "BG_TextureAngle"])
    )

    panels: list[tuple[str, pl.DataFrame]] = [("Mean (all models)", mean_matrix)] + [
        (short_model_name(m), per_model_matrices[m]) for m in models_sorted
    ]

    ncols = 6
    nrows = math.ceil(len(panels) / ncols)
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=[label for label, _ in panels],
        horizontal_spacing=0.04,
        vertical_spacing=0.09,
    )

    fg_labels = [f"{fmt_num(a)}°" for a in fg_angles]
    bg_labels = [f"{fmt_num(a)}°" for a in bg_angles]

    for idx, (_, mat_df) in enumerate(panels):
        row, col = (idx // ncols) + 1, (idx % ncols) + 1
        lookup = {
            (r["FG_TextureAngle"], r["BG_TextureAngle"]): r["Accuracy"]
            for r in mat_df.iter_rows(named=True)
        }
        z = [[lookup.get((fg, bg), float("nan")) for bg in bg_angles] for fg in fg_angles]
        text = [[f"{v * 100:.0f}" for v in row_vals] for row_vals in z]

        fig.add_trace(
            go.Heatmap(
                z=z,
                x=bg_labels,
                y=fg_labels,
                zmin=0.0,
                zmax=1.0,
                colorscale="Viridis",
                text=text,
                texttemplate="%{text}",
                textfont=dict(size=9),
                showscale=(idx == 0),
                colorbar=dict(title="Accuracy", len=0.8) if idx == 0 else None,
            ),
            row=row,
            col=col,
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        template="plotly_white",
        width=260 * ncols + 120,
        height=240 * nrows + 110,
        margin=dict(l=55, r=80, t=80, b=55),
    )
    fig.for_each_annotation(lambda a: a.update(font=dict(size=10)))
    fig.update_xaxes(showline=True, linewidth=1, linecolor="black", mirror=True, tickfont=dict(size=9))
    fig.update_yaxes(showline=True, linewidth=1, linecolor="black", mirror=True, tickfont=dict(size=9))
    for r in range(1, nrows + 1):
        fig.update_yaxes(title_text="FG", title_font=dict(size=10), row=r, col=1)
    for c in range(1, ncols + 1):
        fig.update_xaxes(title_text="BG", title_font=dict(size=10), row=nrows, col=c)
    return fig


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


def process_experiment(
    exp_dir: Path, unmapped_mode: str
) -> list[tuple[go.Figure, Path]]:
    """Compute difficulty summaries, write CSVs, and return (fig, output_path) pairs."""
    exp_name = exp_dir.name
    preds = load_experiment_predictions(exp_dir, unmapped_mode)
    if not preds:
        _logger.warning(f"No predictions_{unmapped_mode}.csv files found in {exp_dir}; skipping.")
        return []

    sample_df = next(iter(preds.values()))
    kind = detect_experiment_kind(sample_df)
    styles = build_model_styles(list(preds.keys()))
    _logger.info(f"[{exp_name}] {len(preds)} models detected (kind={kind})")

    figs_to_save: list[tuple[go.Figure, Path]] = []
    per_model_summaries: dict[str, pl.DataFrame] = {}
    per_model_matrices: dict[str, pl.DataFrame] = {}

    if kind == "outline_dist":
        x_order: list[str] = []
        x_label = "Outline Distance"
        for model_name, df in preds.items():
            summary, x_order, x_label = summarize_outline_dist(df)
            per_model_summaries[model_name] = summary
            model_dir = exp_dir / model_name
            summary.write_csv(model_dir / f"accuracy_by_difficulty_{unmapped_mode}.csv")
            fig = make_per_model_line_fig(
                summary,
                x_order,
                title=f"{exp_name} — {short_model_name(model_name)} [{unmapped_mode}]",
                x_label=x_label,
            )
            figs_to_save.append((fig, model_dir / f"accuracy_by_difficulty_{unmapped_mode}.png"))

        cross_fig = make_cross_model_single_panel_fig(
            per_model_summaries,
            x_order,
            title=f"{exp_name}: Accuracy by Outline Distance [{unmapped_mode}]",
            x_label=x_label,
            styles=styles,
        )
        figs_to_save.append((cross_fig, exp_dir / f"summary_by_difficulty_{unmapped_mode}.png"))

    elif kind == "outline_dist_scale":
        x_order = []
        scales: list[float] = []
        for model_name, df in preds.items():
            summary, x_order, scales = summarize_outline_dist_scale(df)
            per_model_summaries[model_name] = summary
            model_dir = exp_dir / model_name
            summary.write_csv(model_dir / f"accuracy_by_difficulty_{unmapped_mode}.csv")
            fig = make_per_model_segmented_fig(
                summary,
                x_order,
                scales,
                title=f"{exp_name} — {short_model_name(model_name)} [{unmapped_mode}]",
            )
            figs_to_save.append((fig, model_dir / f"accuracy_by_difficulty_{unmapped_mode}.png"))

        cross_fig = make_cross_model_faceted_fig(
            per_model_summaries,
            facet_col="OutlineScale",
            facet_values=scales,
            facet_titles=[f"Outline Scale = {fmt_num(s)}" for s in scales],
            x_order=x_order,
            title=f"{exp_name}: Accuracy by Outline Distance & Scale [{unmapped_mode}]",
            x_label="Outline Distance",
            styles=styles,
            max_cols=3,
        )
        figs_to_save.append((cross_fig, exp_dir / f"summary_by_difficulty_{unmapped_mode}.png"))

    elif kind == "outline_scale":
        x_order = []
        dist_vals = sorted(sample_df["OutlineDistance"].unique().to_list())
        dist_note = f" (distance={fmt_num(dist_vals[0])})" if len(dist_vals) == 1 else ""
        x_label = f"Outline Scale{dist_note}"
        for model_name, df in preds.items():
            summary, x_order = summarize_single_numeric(df, "OutlineScale", prefix="sc=")
            per_model_summaries[model_name] = summary
            model_dir = exp_dir / model_name
            summary.write_csv(model_dir / f"accuracy_by_difficulty_{unmapped_mode}.csv")
            fig = make_per_model_line_fig(
                summary,
                x_order,
                title=f"{exp_name} — {short_model_name(model_name)} [{unmapped_mode}]",
                x_label=x_label,
            )
            figs_to_save.append((fig, model_dir / f"accuracy_by_difficulty_{unmapped_mode}.png"))

        cross_fig = make_cross_model_single_panel_fig(
            per_model_summaries,
            x_order,
            title=f"{exp_name}: Accuracy by Outline Scale [{unmapped_mode}]",
            x_label=x_label,
            styles=styles,
        )
        figs_to_save.append((cross_fig, exp_dir / f"summary_by_difficulty_{unmapped_mode}.png"))

    elif kind == "texture_mode_spacing":
        x_order = []
        modes: list[str] = []
        for model_name, df in preds.items():
            summary, x_order, modes = summarize_texture_mode_spacing(df)
            per_model_summaries[model_name] = summary
            model_dir = exp_dir / model_name
            summary.write_csv(model_dir / f"accuracy_by_difficulty_{unmapped_mode}.csv")
            fig = make_per_model_textured_fig(
                summary,
                x_order,
                modes,
                title=f"{exp_name} — {short_model_name(model_name)} [{unmapped_mode}]",
            )
            figs_to_save.append((fig, model_dir / f"accuracy_by_difficulty_{unmapped_mode}.png"))

        cross_fig = make_cross_model_faceted_fig(
            per_model_summaries,
            facet_col="TextureMode",
            facet_values=modes,
            facet_titles=[f"Texture: {m}" for m in modes],
            x_order=x_order,
            title=f"{exp_name}: Accuracy by Texture Mode & Spacing [{unmapped_mode}]",
            x_label="Texture Spacing (flat = baseline)",
            styles=styles,
            baseline_mode="flat",
            max_cols=2,
        )
        figs_to_save.append((cross_fig, exp_dir / f"summary_by_difficulty_{unmapped_mode}.png"))

    elif kind in ("texture_scale", "texture_spacing"):
        col = "TextureScale" if kind == "texture_scale" else "TextureSpacing"
        prefix = "sc=" if kind == "texture_scale" else "s="
        other_col = "TextureSpacing" if kind == "texture_scale" else "TextureScale"
        other_vals = sorted(sample_df[other_col].unique().to_list())
        other_note = (
            f" ({other_col.replace('Texture', '').lower()}={fmt_num(other_vals[0])})"
            if len(other_vals) == 1
            else ""
        )
        x_label = f"{col.replace('Texture', 'Texture ')}{other_note}"
        x_order = []
        for model_name, df in preds.items():
            summary, x_order = summarize_single_numeric(df, col, prefix=prefix)
            per_model_summaries[model_name] = summary
            model_dir = exp_dir / model_name
            summary.write_csv(model_dir / f"accuracy_by_difficulty_{unmapped_mode}.csv")
            fig = make_per_model_line_fig(
                summary,
                x_order,
                title=f"{exp_name} — {short_model_name(model_name)} [{unmapped_mode}]",
                x_label=x_label,
            )
            figs_to_save.append((fig, model_dir / f"accuracy_by_difficulty_{unmapped_mode}.png"))

        cross_fig = make_cross_model_single_panel_fig(
            per_model_summaries,
            x_order,
            title=f"{exp_name}: Accuracy by {col.replace('Texture', 'Texture ')} [{unmapped_mode}]",
            x_label=x_label,
            styles=styles,
        )
        figs_to_save.append((cross_fig, exp_dir / f"summary_by_difficulty_{unmapped_mode}.png"))

    elif kind == "composite_angles":
        diff_order: list[str] = []
        fg_angles: list[float] = []
        bg_angles: list[float] = []
        for model_name, df in preds.items():
            diff_summary, mat_summary, diff_order, fg_angles, bg_angles = (
                summarize_composite_angles(df)
            )
            per_model_summaries[model_name] = diff_summary
            per_model_matrices[model_name] = mat_summary
            model_dir = exp_dir / model_name
            diff_summary.write_csv(model_dir / f"accuracy_by_difficulty_{unmapped_mode}.csv")
            mat_summary.write_csv(model_dir / f"accuracy_by_angle_matrix_{unmapped_mode}.csv")

            diff_fig = make_per_model_line_fig(
                diff_summary,
                diff_order,
                title=f"{exp_name} — {short_model_name(model_name)} [{unmapped_mode}]",
                x_label="Angle Difference |FG - BG|",
            )
            mat_fig = make_per_model_angle_heatmap(
                mat_summary,
                fg_angles,
                bg_angles,
                title=f"{exp_name} (FG vs BG Angle)<br>{short_model_name(model_name)} [{unmapped_mode}]",
            )
            figs_to_save.append((diff_fig, model_dir / f"accuracy_by_difficulty_{unmapped_mode}.png"))
            figs_to_save.append((mat_fig, model_dir / f"accuracy_by_angle_matrix_{unmapped_mode}.png"))

        cross_diff_fig = make_cross_model_single_panel_fig(
            per_model_summaries,
            diff_order,
            title=f"{exp_name}: Accuracy by Angle Difference |FG - BG| [{unmapped_mode}]",
            x_label="Angle Difference |FG - BG|",
            styles=styles,
        )
        cross_mat_fig = make_cross_model_angle_heatmap_grid(
            per_model_matrices,
            fg_angles,
            bg_angles,
            title=f"{exp_name}: Accuracy by (FG, BG) Angle Pair (%) [{unmapped_mode}]",
        )
        figs_to_save.append((cross_diff_fig, exp_dir / f"summary_by_difficulty_{unmapped_mode}.png"))
        figs_to_save.append((cross_mat_fig, exp_dir / f"summary_angle_matrix_{unmapped_mode}.png"))

        # Save combined 4x4 angle matrix CSV
        combined_mat = pl.concat(
            [
                m_df.with_columns(
                    pl.lit(m_name).alias("Model"),
                    pl.lit(styles[m_name]["family"]).alias("Family"),
                ).select(["Model", "Family"] + m_df.columns)
                for m_name in ordered_models(list(per_model_matrices.keys()))
                for m_df in [per_model_matrices[m_name]]
            ],
            how="vertical",
        )
        combined_mat.write_csv(exp_dir / f"summary_angle_matrix_{unmapped_mode}.csv")

    elif kind == "composite_letters":
        x_order = []
        for model_name, df in preds.items():
            summary, x_order = summarize_composite_letters(df)
            per_model_summaries[model_name] = summary
            model_dir = exp_dir / model_name
            summary.write_csv(model_dir / f"accuracy_by_difficulty_{unmapped_mode}.csv")
            fig = make_per_model_line_fig(
                summary,
                x_order,
                title=f"{exp_name} — {short_model_name(model_name)} [{unmapped_mode}]",
                x_label="Foreground / Background Letter",
                as_bar=True,
            )
            figs_to_save.append((fig, model_dir / f"accuracy_by_difficulty_{unmapped_mode}.png"))

        cross_fig = make_cross_model_single_panel_fig(
            per_model_summaries,
            x_order,
            title=f"{exp_name}: Accuracy by FG / BG Letter Pair [{unmapped_mode}]",
            x_label="Foreground / Background Letter",
            styles=styles,
        )
        figs_to_save.append((cross_fig, exp_dir / f"summary_by_difficulty_{unmapped_mode}.png"))

    # Write combined cross-model summary CSV
    combined = pl.concat(
        [
            s_df.with_columns(
                pl.lit(m_name).alias("Model"),
                pl.lit(styles[m_name]["family"]).alias("Family"),
            ).select(["Model", "Family"] + s_df.columns)
            for m_name in ordered_models(list(per_model_summaries.keys()))
            for s_df in [per_model_summaries[m_name]]
        ],
        how="vertical",
    )
    combined.write_csv(exp_dir / f"summary_by_difficulty_{unmapped_mode}.csv")

    return figs_to_save


def main(
    results_root: str | Path = "data/results/shape_recognition",
    experiments: list[str] | None = None,
    unmapped_mode: str = "discard",
    scale: float = 2.0,
):
    results_root = Path(results_root)
    if not results_root.exists():
        raise FileNotFoundError(f"Results root not found: {results_root}")

    if experiments:
        exp_dirs = [results_root / e for e in experiments]
    else:
        exp_dirs = sorted(p for p in results_root.iterdir() if p.is_dir())

    all_exports: list[tuple[go.Figure, Path]] = []
    for exp_dir in exp_dirs:
        if not exp_dir.exists():
            _logger.warning(f"Experiment folder does not exist: {exp_dir}; skipping.")
            continue
        all_exports.extend(process_experiment(exp_dir, unmapped_mode))

    if not all_exports:
        _logger.warning("No figures to export.")
        return

    _logger.info(f"Batch-exporting {len(all_exports)} figures via Plotly/Kaleido...")
    figs = [f for f, _ in all_exports]
    paths = [p for _, p in all_exports]
    pio.write_images(figs, paths, scale=scale)
    _logger.info(f"Done! Exported {len(all_exports)} plots under {results_root}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split shape recognition results by difficulty and generate per-model and cross-model plots."
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default="data/results/shape_recognition",
        help="Root directory containing shape recognition experiment folders.",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of experiment folders to process (defaults to all).",
    )
    parser.add_argument(
        "--unmapped_mode",
        type=str,
        choices=["discard", "not_known"],
        default="discard",
        help="Prediction mode suffix to load (predictions_<mode>.csv).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="PNG export scale factor.",
    )
    args = parser.parse_args()
    main(**vars(args))
