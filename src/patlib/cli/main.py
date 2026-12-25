"""patlib CLI（design.md §3・§6、specification.md §12〜§13）.

- `patlib simulate <project.yaml> [--force] [--region NAME]`: 保存済みプロジェクトを再計算し
  Zarr 出力。`regions:` があれば領域ごとに `<output>_<name>.zarr` も保存する
- `patlib render <result.zarr> [--png PATH]`: 保存結果を表示（表示不可なら PNG 保存）
- `patlib evaluate <project.yaml> --phases <json> --region <json>`: 位相列と領域から評価指標

異常系は stderr へメッセージを出し、終了コード非 0 を返す。
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from patlib.algorithms.registry import UnknownAlgorithmError, resolve
from patlib.core.grid import GridMemoryError
from patlib.data import project as project_mod
from patlib.data import zarr_io
from patlib.data.dataset import from_dataset, to_dataset
from patlib.engine.field_service import FieldResult
from patlib.propagation.point_source import PointSourceModel

logger = logging.getLogger(__name__)

#: manual 等ターゲット不要のアルゴリズム向けの既定ターゲット
_DEFAULT_TARGETS = [[0.0, 0.0, 0.0]]


def _cmd_simulate(args: argparse.Namespace) -> int:
    loaded = project_mod.load(args.project)
    cfg = loaded.config
    precision = cfg.solver.precision
    if precision == "double":
        import jax

        jax.config.update("jax_enable_x64", True)

    algorithm = resolve(cfg.algorithm.name)
    params = dict(cfg.algorithm.params)
    targets = params.pop("targets", _DEFAULT_TARGETS)
    state = algorithm.run(loaded.array, cfg.medium, targets, **params)
    driven = loaded.array.with_drive(state.phases_array(), state.amplitudes_array())
    model = PointSourceModel(chunk_size=cfg.solver.chunk_size)

    region_grids = cfg.region_grids()
    only = getattr(args, "region", None)
    if only is not None and only not in region_grids:
        available = ", ".join(region_grids) or "（領域定義なし）"
        raise ValueError(f"未知の領域名です: {only!r}（定義済み: {available}）")

    def run_grid(grid, resolution, name, out_path):
        grid.validate_memory(precision)
        started = time.perf_counter()
        pressure = model.compute_pressure(driven, cfg.medium, grid.points(precision), precision)
        solve_seconds = time.perf_counter() - started
        result = FieldResult(
            pressure=pressure,
            grid=grid,
            resolution=resolution,
            solve_seconds=solve_seconds,
            transfer_seconds=0.0,
            phases=state.phases_array(),
            name=name,
        )
        ds = to_dataset(
            result,
            array=driven,
            medium=cfg.medium,
            particle=cfg.particle,
            algorithm={"name": cfg.algorithm.name, "params": cfg.algorithm.params},
            precision=precision,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _save_or_cleanup(ds, out_path, force=args.force)
        label = f"領域 {name}" if name else "全体"
        print(f"保存しました（{label}）: {out_path}（solve {solve_seconds:.2f} s）")

    if only is None:
        _, high = cfg.grid.to_grids()
        run_grid(high, "high", None, loaded.output_path)
    for name, grid in region_grids.items():
        if only is not None and name != only:
            continue
        run_grid(grid, "region", name, _region_output_path(loaded.output_path, name))
    return 0


def _region_output_path(output_path: Path, name: str) -> Path:
    """領域 Zarr の保存先 `<output>_<name>.zarr`（design §2.5）."""
    return output_path.with_name(f"{output_path.stem}_{name}{output_path.suffix}")


def _save_or_cleanup(ds, out_path: Path, force: bool) -> None:
    """Zarr 保存。書込中の例外では部分ファイルを削除してから再送出する（design §5）."""
    existed_before = out_path.exists()
    try:
        zarr_io.save(ds, out_path, force=force)
    except FileExistsError:
        raise
    except Exception:
        if not existed_before and out_path.exists():
            shutil.rmtree(out_path, ignore_errors=True)
        raise


def _show_interactive(result: FieldResult, quantity: str) -> None:
    """対話ウィンドウで表示する。初期化不可は DisplayInitError（render が PNG へ切替）."""
    import pyvista as pv

    from patlib.visualization.pyvista_view import DisplayInitError, to_image_data

    try:
        plotter = pv.Plotter(title="patlib render")
    except Exception as exc:  # ヘッドレス環境等
        raise DisplayInitError(f"表示を初期化できません: {exc}") from exc
    plotter.add_volume(to_image_data(result, quantity), scalars="value")
    plotter.show_bounds(xtitle="x [mm]", ytitle="y [mm]", ztitle="z [mm]")
    plotter.show()


def _render_png(result: FieldResult, path: Path, quantity: str) -> None:
    import pyvista as pv

    from patlib.visualization.pyvista_view import to_image_data

    plotter = pv.Plotter(off_screen=True, window_size=(960, 720))
    plotter.add_volume(to_image_data(result, quantity), scalars="value")
    plotter.show_bounds(xtitle="x [mm]", ytitle="y [mm]", ztitle="z [mm]")
    plotter.screenshot(str(path))
    plotter.close()
    print(f"PNG を保存しました: {path}")


def _cmd_render(args: argparse.Namespace) -> int:
    from patlib.visualization.pyvista_view import DisplayInitError

    ds = zarr_io.load(args.result)
    result = from_dataset(ds)
    if args.png is not None:
        _render_png(result, Path(args.png), args.quantity)
        return 0
    try:
        _show_interactive(result, args.quantity)
    except DisplayInitError as exc:
        fallback = Path(args.result).with_suffix(".png")
        logger.warning("%s。PNG 保存へフォールバックします: %s", exc, fallback)
        _render_png(result, fallback, args.quantity)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    """位相列と領域から評価指標を算出する（optimization-loop design §2.4〜§2.6）."""
    from patlib.analysis import metrics as mt
    from patlib.analysis import prompt as pr
    from patlib.analysis import proposal as pp
    from patlib.analysis import region_points as rp

    loaded = project_mod.load(args.project)
    cfg = loaded.config
    array = loaded.array
    n = len(array.transducers)
    region_path = Path(args.region)
    if not region_path.exists():
        raise FileNotFoundError(f"領域ファイルがありません: {region_path}")
    region = (
        rp.read_csv(region_path)
        if region_path.suffix.lower() == ".csv"
        else rp.read_json(region_path)
    )
    phases_path = Path(args.phases)
    if not phases_path.exists():
        raise FileNotFoundError(f"位相列ファイルがありません: {phases_path}")
    proposal = pp.load_proposal(phases_path, n)
    baseline_phases = None
    if args.baseline is not None:
        baseline_path = Path(args.baseline)
        if not baseline_path.exists():
            raise FileNotFoundError(f"基準位相列ファイルがありません: {baseline_path}")
        baseline_phases = pp.load_proposal(baseline_path, n, source="baseline").phases
    evaluated = pp.evaluate_proposal(
        array, cfg.medium, cfg.particle, region, proposal, baseline_phases, cfg.solver.precision
    )
    print(f"領域 {region.count} 点 / 素子 {n} / 精度 {cfg.solver.precision}")
    print(mt.format_table(evaluated.metrics))
    if args.prompt_out is not None:
        text = pr.build_prompt(
            array.with_drive(evaluated.phases),
            cfg.medium,
            region,
            evaluated.phases,
            evaluated.metrics,
            attachment_name=region_path.name,
        )
        pr.save_prompt(text, args.prompt_out)
        print(f"プロンプトを保存しました: {args.prompt_out}")
    if args.accept_out is not None:
        pp.accept(evaluated, array, args.accept_out)
        print(f"採用した位相列を保存しました: {args.accept_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="patlib", description="patlib CLI（再現実行）")
    sub = parser.add_subparsers(dest="command", required=True)

    simulate = sub.add_parser("simulate", help="project.yaml を再計算して Zarr 出力")
    simulate.add_argument("project", type=Path, help="project.yaml のパス")
    simulate.add_argument("--force", action="store_true", help="既存の出力 Zarr を上書きする")
    simulate.add_argument(
        "--region",
        default=None,
        metavar="NAME",
        help="指定した部分空間のみ計算・保存する（全体ボリュームは計算しない）",
    )
    simulate.set_defaults(func=_cmd_simulate)

    render = sub.add_parser("render", help="保存結果（Zarr）を表示")
    render.add_argument("result", type=Path, help="result.zarr のパス")
    render.add_argument("--png", type=Path, default=None, help="表示せず PNG に保存する")
    render.add_argument(
        "--quantity", default="spl", help="表示物理量（既定 spl。rms / instantaneous / phase）"
    )
    render.set_defaults(func=_cmd_render)

    evaluate = sub.add_parser("evaluate", help="位相列と領域から評価指標を算出（最適化ループ）")
    evaluate.add_argument("project", type=Path, help="project.yaml のパス")
    evaluate.add_argument("--phases", type=Path, required=True, help='{"phases": [...]} の JSON')
    evaluate.add_argument("--region", type=Path, required=True, help="領域座標リスト（JSON/CSV）")
    evaluate.add_argument("--baseline", type=Path, default=None, help="比較する基準位相列 JSON")
    evaluate.add_argument("--prompt-out", type=Path, default=None, help="最適化プロンプトの保存先")
    evaluate.add_argument(
        "--accept-out", type=Path, default=None, help="採用位相列（PATState）の保存先"
    )
    evaluate.set_defaults(func=_cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        UnknownAlgorithmError,
        GridMemoryError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
