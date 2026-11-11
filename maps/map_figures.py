from __future__ import annotations

"""Create Brazil maps for the state-level data-center allocation results.

The script reads the processed outputs produced by the pipeline and writes:

* fig15_brazil_nsga2_allocation_maps.pdf: three maps for the 250, 500 and
  1,000 MW scenarios. Darker states receive a larger mean share across the
  NSGA-II solutions; labels show the five largest shares in each scenario.
* fig16_brazil_readiness_map.pdf: the descriptive readiness profile.
* map_state_summary.csv: the exact values used in the maps.

State geometry is loaded from an explicit GeoJSON/Shapefile, geobr, or the
IBGE state-malha API. The geometry is cached under the output directory.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd


def _locate_pipeline_src() -> Path | None:
    """Find this project's src directory even when the script is copied out."""
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here / "src",
        here / "energy_dc_profile_pipeline" / "src",
        here.parent / "src",
        here.parent / "energy_dc_profile_pipeline" / "src",
    ]
    for candidate in candidates:
        if (candidate / "common.py").exists():
            return candidate
    return None


_PIPELINE_SRC = _locate_pipeline_src()
if _PIPELINE_SRC is not None:
    sys.path.insert(0, str(_PIPELINE_SRC))

try:
    # The local project module must win over any unrelated PyPI package named
    # ``common``. Do not install ``common`` from PyPI for this script.
    from common import UF_CODES, load_config, normalize_uf, output_root
except ImportError:
    # Standalone fallback: this keeps the map script usable when only the map
    # file was copied and the rest of the pipeline source is not beside it.
    import re
    import unicodedata
    import yaml

    UF_CODES = [
        "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT",
        "MS", "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO",
        "RR", "SC", "SP", "SE", "TO",
    ]
    _UF_NAMES = {
        "acre": "AC", "alagoas": "AL", "amapa": "AP", "amazonas": "AM",
        "bahia": "BA", "ceara": "CE", "distrito federal": "DF",
        "espirito santo": "ES", "goias": "GO", "maranhao": "MA",
        "mato grosso": "MT", "mato grosso do sul": "MS", "minas gerais": "MG",
        "para": "PA", "paraiba": "PB", "parana": "PR", "pernambuco": "PE",
        "piaui": "PI", "rio de janeiro": "RJ", "rio grande do norte": "RN",
        "rio grande do sul": "RS", "rondonia": "RO", "roraima": "RR",
        "santa catarina": "SC", "sao paulo": "SP", "sergipe": "SE",
        "tocantins": "TO",
    }

    def load_config(path):
        with Path(path).open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def output_root(config):
        root = Path(config["output_root"]).expanduser()
        for name in ["processed", "models", "nsga2", "statistics", "tables", "figures", "logs"]:
            (root / name).mkdir(parents=True, exist_ok=True)
        return root

    def normalize_uf(value):
        if value is None or pd.isna(value):
            return None
        text = str(value).strip()
        if text.upper() in UF_CODES:
            return text.upper()
        key = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode("ascii")
        key = re.sub(r"[^a-z0-9]+", " ", key).strip()
        if key in _UF_NAMES:
            return _UF_NAMES[key]
        for name, code in sorted(_UF_NAMES.items(), key=lambda item: len(item[0]), reverse=True):
            if re.search(rf"\b{re.escape(name)}\b", key):
                return code
        return None
finally:
    # ``src/statistics.py`` has the same name as Python's standard-library
    # module ``statistics``. Keep the local path only long enough to import
    # this project's ``common.py``; otherwise GeoPandas can import the wrong
    # module and fail before any map is drawn.
    if _PIPELINE_SRC is not None:
        try:
            sys.path.remove(str(_PIPELINE_SRC))
        except ValueError:
            pass


IBGE_STATES_URL = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR"
    "?intrarregiao=UF&formato=application/vnd.geo+json&qualidade=minima"
)
JSDLIVR_STATES_URL = (
    "https://cdn.jsdelivr.net/gh/henriquemalvar/br-geojson@main/dist/estados.geojson"
)

IBGE_CODE_TO_UF = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA",
    "16": "AP", "17": "TO", "21": "MA", "22": "PI", "23": "CE",
    "24": "RN", "25": "PB", "26": "PE", "27": "AL", "28": "SE",
    "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP",
    "41": "PR", "42": "SC", "43": "RS", "50": "MS", "51": "MT",
    "52": "GO", "53": "DF",
}


def require_geopandas():
    try:
        import geopandas as gpd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Este script precisa de geopandas. Instale-o no ambiente existente "
            "com: conda install -n energy-dc-profile -c conda-forge geopandas"
        ) from exc
    return gpd


def _find_property_column(gdf, candidates: list[str]) -> str | None:
    normalized = {str(c).strip().casefold(): c for c in gdf.columns}
    for candidate in candidates:
        if candidate.casefold() in normalized:
            return normalized[candidate.casefold()]
    return None


def _geometry_uf(gdf) -> pd.Series:
    """Extract UF codes from common IBGE/geobr/local geometry schemas."""
    code_col = _find_property_column(
        gdf,
        [
            "UF", "uf", "sigla", "abbrev_state", "abbrev", "state_abbr",
            "name_state", "nome", "name", "state", "NM_UF", "NM_ESTADO",
            "codarea", "code_state", "id",
        ],
    )
    if code_col is None:
        raise RuntimeError(
            "Não encontrei a coluna de identificação estadual na geometria. "
            f"Colunas disponíveis: {list(gdf.columns)}"
        )

    def convert(value):
        text = "" if pd.isna(value) else str(value).strip()
        if text in IBGE_CODE_TO_UF:
            return IBGE_CODE_TO_UF[text]
        if text.isdigit() and text.zfill(2) in IBGE_CODE_TO_UF:
            return IBGE_CODE_TO_UF[text.zfill(2)]
        return normalize_uf(text)

    result = gdf[code_col].map(convert)
    if result.notna().sum() < 20:
        raise RuntimeError(
            "A geometria foi lida, mas menos de 20 UFs foram reconhecidas. "
            f"Coluna usada: {code_col}; exemplos: {gdf[code_col].head().tolist()}"
        )
    return result


def load_geometry(root: Path, explicit_path: str | None):
    gpd = require_geopandas()
    cache = root / "processed" / "brazil_states_ibge.geojson"

    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    candidates.extend(
        [
            root / "processed" / "brazil_states.geojson",
            root / "processed" / "brazil_states.shp",
            root / "geodata" / "brazil_states.geojson",
        ]
    )
    for path in candidates:
        if path.exists():
            gdf = gpd.read_file(path)
            gdf["UF"] = _geometry_uf(gdf)
            return gdf[gdf["UF"].isin(UF_CODES)].copy()

    # geobr is convenient when it is already installed, but it is optional.
    try:
        import geobr  # type: ignore

        gdf = geobr.read_state(year=2020, simplified=True)
        gdf["UF"] = _geometry_uf(gdf)
        return gdf[gdf["UF"].isin(UF_CODES)].copy()
    except Exception:
        pass

    # Last resort: official IBGE state boundaries. The first source is the IBGE
    # API; the second is a GeoJSON mirror generated from IBGE data and served by
    # jsDelivr. Cache the successful response so later runs are offline.
    cache.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in [IBGE_STATES_URL, JSDLIVR_STATES_URL]:
        temporary = cache.with_suffix(".download")
        try:
            if temporary.exists():
                temporary.unlink()
            urllib.request.urlretrieve(url, temporary)
            gdf = gpd.read_file(temporary)
            gdf["UF"] = _geometry_uf(gdf)
            temporary.replace(cache)
            return gdf[gdf["UF"].isin(UF_CODES)].copy()
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    raise RuntimeError(
        "Não foi possível carregar a geometria dos estados. Passe um arquivo "
        "com --geojson /caminho/estados.geojson. Fontes tentadas: "
        + " | ".join(errors)
    )


def read_inputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    priority_path = root / "nsga2" / "state_priority_by_scenario.csv"
    profile_path = root / "processed" / "state_current_profile.csv"
    if not priority_path.exists():
        raise FileNotFoundError(f"Arquivo ausente: {priority_path}")
    if not profile_path.exists():
        raise FileNotFoundError(f"Arquivo ausente: {profile_path}")

    priority = pd.read_csv(priority_path)
    profile = pd.read_csv(profile_path)
    priority["UF"] = priority["UF"].map(normalize_uf)
    profile["UF"] = profile["UF"].map(normalize_uf)
    priority["scenario_mw"] = pd.to_numeric(priority["scenario_mw"], errors="coerce")
    priority["mean_share"] = pd.to_numeric(priority["mean_share"], errors="coerce")
    priority["mean_allocated_mw"] = pd.to_numeric(priority["mean_allocated_mw"], errors="coerce")
    profile["readiness_composite_descriptive"] = pd.to_numeric(
        profile["readiness_composite_descriptive"], errors="coerce"
    )
    priority = priority.dropna(subset=["UF", "scenario_mw", "mean_share"])
    profile = profile.dropna(subset=["UF"])
    return priority, profile


def annotate_top_states(ax, merged: pd.DataFrame, n: int = 5) -> None:
    top = merged.nlargest(n, "mean_share")

    for _, row in top.iterrows():
        point = row.geometry.representative_point()
        label = f"{row['UF']}\n{100.0 * row['mean_share']:.1f}%"

        if row["UF"] == "PR":
            offset = (-30, 8)
            arrow = {
                "arrowstyle": "-",
                "color": "black",
                "lw": 0.7,
            }
        else:
            offset = (2, 2)
            arrow = None

        ax.annotate(
            label,
            xy=(point.x, point.y),
            xytext=offset,
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "black",
                "alpha": 0.85,
            },
            arrowprops=arrow,
        )


def plot_allocation_maps(gdf, priority: pd.DataFrame, out: Path, font_size: int) -> None:
    scenarios = sorted(priority["scenario_mw"].unique())
    if not scenarios:
        raise RuntimeError("Nenhum cenário encontrado em state_priority_by_scenario.csv")
    vmax = max(float(priority["mean_share"].max()), 1e-9)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("Greys")

    # Reserve a dedicated right-hand column for the colorbar. Passing the
    # colorbar through ``fig.colorbar(..., ax=axes)`` and then calling
    # ``tight_layout`` can place it over the last map.
    fig, axes = plt.subplots(
        1,
        len(scenarios),
        figsize=(5.3 * len(scenarios) + 1.0, 8.0),
        constrained_layout=False,
    )
    axes = np.atleast_1d(axes)
    for ax, scenario in zip(axes, scenarios):
        q = priority[priority["scenario_mw"].eq(scenario)].copy()
        merged = gdf.merge(q, on="UF", how="left")
        merged.plot(
            ax=ax,
            column="mean_share",
            cmap=cmap,
            norm=norm,
            edgecolor="black",
            linewidth=0.35,
            missing_kwds={"color": "white", "edgecolor": "black", "hatch": "///"},
        )
        annotate_top_states(ax, merged)
        ax.set_title(f"{scenario:.0f} MW", fontsize=font_size + 2)
        ax.set_axis_off()

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    # A fixed, independent axis keeps the legend outside the third map.
    cbar_ax = fig.add_axes([0.895, 0.18, 0.022, 0.64])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Mean allocation share", fontsize=font_size)
    cbar.ax.tick_params(labelsize=font_size - 2)
    fig.suptitle(
        "NSGA-II allocation across Brazilian states",
        fontsize=font_size + 3,
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        "Darker states receive a larger mean share across feasible Pareto solutions; labels show the five largest shares.",
        ha="center",
        fontsize=font_size - 2,
    )
    fig.subplots_adjust(left=0.02, right=0.86, bottom=0.07, top=0.90, wspace=0.03)
    fig.savefig(out / "fig15_brazil_nsga2_allocation_maps.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_readiness_map(gdf, profile: pd.DataFrame, out: Path, font_size: int) -> None:
    merged = gdf.merge(profile[["UF", "readiness_composite_descriptive"]], on="UF", how="left")
    fig, ax = plt.subplots(figsize=(8.5, 9.5))
    merged.plot(
        ax=ax,
        column="readiness_composite_descriptive",
        cmap="Greys",
        edgecolor="black",
        linewidth=0.4,
        legend=True,
        legend_kwds={"label": "Descriptive readiness score", "shrink": 0.7},
        missing_kwds={"color": "white", "edgecolor": "black", "hatch": "///"},
    )
    top = merged.nlargest(8, "readiness_composite_descriptive")
    for _, row in top.iterrows():
        point = row.geometry.representative_point()
        ax.annotate(
            f"{row['UF']} {row['readiness_composite_descriptive']:.2f}",
            xy=(point.x, point.y),
            xytext=(2, 2),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "black", "alpha": 0.85},
        )
    ax.set_title("Descriptive readiness profile of Brazilian states", fontsize=font_size + 2)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out / "fig16_brazil_readiness_map.pdf", bbox_inches="tight")
    plt.close(fig)


def resolve_config_path(requested: str) -> Path:
    """Resolve config.yaml from common project layouts."""
    requested_path = Path(requested).expanduser()
    if requested_path.exists():
        return requested_path
    if requested != "config.yaml":
        raise FileNotFoundError(f"Arquivo de configuração ausente: {requested_path}")

    here = Path(__file__).resolve().parent
    candidates = [
        Path.cwd() / "config.yaml",
        here / "config.yaml",
        here / "energy_dc_profile_pipeline" / "config.yaml",
        here.parent / "config.yaml",
        here.parent / "energy_dc_profile_pipeline" / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Não encontrei config.yaml. Execute com --config /caminho/config.yaml. "
        f"Locais procurados: {candidates}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--geojson", default=None, help="Optional local GeoJSON/Shapefile with state boundaries")
    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    root = output_root(config)
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    font_size = int(config.get("plot", {}).get("font_size", 16))
    priority, profile = read_inputs(root)
    gdf = load_geometry(root, args.geojson)

    summary = priority.merge(
        profile[["UF", "readiness_composite_descriptive"]], on="UF", how="left"
    )
    summary.to_csv(out / "map_state_summary.csv", index=False, encoding="utf-8-sig")
    plot_allocation_maps(gdf, priority, out, font_size)
    plot_readiness_map(gdf, profile, out, font_size)
    print(f"[maps] generated: {out / 'fig15_brazil_nsga2_allocation_maps.pdf'}")
    print(f"[maps] generated: {out / 'fig16_brazil_readiness_map.pdf'}")
    print(f"[maps] summary:   {out / 'map_state_summary.csv'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[maps] ERROR: {exc}", file=sys.stderr)
        raise
