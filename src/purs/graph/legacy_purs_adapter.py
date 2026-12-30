"""Compatibility entry for old callers. All actual graphs use the current shared units."""
from pathlib import Path
import pandas as pd

from purs.graph.dataset import read_graph_table, validate_ids
from purs.graph.features import iter_graph_features

def _build_graph_dist_for_rows(rows):
    if not rows:
        return {}
    table = pd.DataFrame(rows)
    table["Compound ID"] = table["Compound ID"].map(str)
    validate_ids(table["Compound ID"])
    return {key:f.to_torchgraph() for key,f in iter_graph_features(table)}


def _write_skip_report(source_path, skipped_rows):
    if not skipped_rows:
        return None
    source_path = Path(source_path)
    report_path = source_path.with_name(f"{source_path.stem}_legacy_graph_skipped.csv")
    pd.DataFrame(skipped_rows).to_csv(report_path, index=False)
    return report_path


def build_graph_dist_from_csv(file_name):
    """Preserve the old per-row diagnostic fallback for explicit legacy calls."""
    df, _ = read_graph_table(file_name, infer_target=False)
    rows = df[["Compound ID","smiles"]].to_dict(orient="records")

    try:
        return _build_graph_dist_for_rows(rows)
    except Exception as bulk_exc:
        graph_dist = {}
        skipped_rows = []
        for row in rows:
            try:
                graph_dist.update(_build_graph_dist_for_rows([row]))
            except Exception as row_exc:
                skipped_rows.append(
                    {
                        "Compound ID": row["Compound ID"],
                        "smiles": row["smiles"],
                        "error_type": type(row_exc).__name__,
                        "error_message": str(row_exc),
                    }
                )

        report_path = _write_skip_report(file_name, skipped_rows)
        if not graph_dist:
            raise RuntimeError(
                f"Legacy graph construction failed for every row in {file_name}. "
                f"First bulk error: {type(bulk_exc).__name__}: {bulk_exc}"
            ) from bulk_exc

        message = (
            f"[legacy_purs_adapter] bulk graph build failed for {file_name}; "
            f"recovered {len(graph_dist)} graphs with per-row fallback and skipped {len(skipped_rows)} rows. "
            f"First bulk error: {type(bulk_exc).__name__}: {bulk_exc}"
        )
        if report_path is not None:
            message += f" Skip report: {report_path}"
        print(message)
        return graph_dist
