"""T92〜T95: data.dataset / data.zarr_io の振る舞いテスト（plan.md P11、design.md §5.2）."""

import json

import numpy as np
import pytest

from patlib.core.grid import Grid
from patlib.data import dataset as ds_mod
from patlib.data import zarr_io
from patlib.engine.field_service import FieldResult
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.propagation.point_source import PointSourceModel

ARRAY = TransducerArray.square_grid(n=2)
MEDIUM = Medium()
PARTICLE = Particle()
GRID = Grid(bounds=((-0.01, 0.01), (-0.01, 0.01), (0.03, 0.05)), divisions=(4, 3, 5))


def make_result():
    phases = np.linspace(0.0, 1.0, len(ARRAY.transducers))
    driven = ARRAY.with_drive(phases)
    pressure = PointSourceModel().compute_pressure(driven, MEDIUM, GRID.points())
    return FieldResult(
        pressure=pressure,
        grid=GRID,
        resolution="low",
        solve_seconds=0.123,
        transfer_seconds=0.001,
        phases=phases,
    )


def make_dataset():
    return ds_mod.to_dataset(
        make_result(),
        array=ARRAY,
        medium=MEDIUM,
        particle=PARTICLE,
        algorithm={"name": "manual", "params": {}},
        precision="single",
    )


class TestToDataset:
    """T92: 座標・単位・§13 メタデータ完備."""

    def test_coords_and_metadata(self):
        ds = make_dataset()
        assert ds["pressure_complex"].dims == ("z", "y", "x")
        np.testing.assert_allclose(ds.coords["x"].values, GRID.axes()[0])
        np.testing.assert_allclose(ds.coords["z"].values, GRID.axes()[2])
        assert ds["pressure_complex"].attrs["units"] == "Pa"
        for key in (
            "patlib_dataset_version",
            "patlib_version",
            "git_commit",
            "python_version",
            "platform",
            "jax_version",
            "jax_backend",
            "precision",
            "created_at",
            "solve_seconds",
        ):
            assert key in ds.attrs, key
        assert json.loads(ds.attrs["array_config"])["name"] == ARRAY.name
        assert json.loads(ds.attrs["medium_config"])["temperature"] == MEDIUM.temperature
        assert json.loads(ds.attrs["particle_config"])["radius"] == PARTICLE.radius
        assert json.loads(ds.attrs["algorithm_config"])["name"] == "manual"
        np.testing.assert_allclose(json.loads(ds.attrs["drive_phases"]), make_result().phases)

    def test_git_unavailable_records_unknown(self, monkeypatch):
        import subprocess

        def fail(*args, **kwargs):
            raise OSError("git がない環境")

        monkeypatch.setattr(subprocess, "run", fail)
        ds_mod.git_commit.cache_clear()
        try:
            assert ds_mod.git_commit() == "unknown"
        finally:
            ds_mod.git_commit.cache_clear()

    def test_from_dataset_roundtrip(self):
        result = make_result()
        ds = ds_mod.to_dataset(result, precision="single")
        back = ds_mod.from_dataset(ds)
        np.testing.assert_array_equal(back.pressure, result.pressure)
        assert back.grid.divisions == GRID.divisions
        np.testing.assert_allclose(back.grid.bounds, GRID.bounds)
        np.testing.assert_allclose(back.phases, result.phases)


class TestZarrRoundtrip:
    """T93: 保存 → 読込で複素音圧がビット同一."""

    def test_bit_identical(self, tmp_path):
        ds = make_dataset()
        path = tmp_path / "field.zarr"
        zarr_io.save(ds, path)
        loaded = zarr_io.load(path)
        np.testing.assert_array_equal(
            loaded["pressure_complex"].values, ds["pressure_complex"].values
        )
        assert loaded.attrs["patlib_version"] == ds.attrs["patlib_version"]

    def test_load_missing_path(self, tmp_path):
        with pytest.raises(ValueError, match="読込"):
            zarr_io.load(tmp_path / "not_there.zarr")


class TestOverwritePolicy:
    """T94: 既存パスは拒否、force で上書き."""

    def test_reject_then_force(self, tmp_path):
        ds = make_dataset()
        path = tmp_path / "field.zarr"
        zarr_io.save(ds, path)
        with pytest.raises(FileExistsError, match="force"):
            zarr_io.save(ds, path)
        zarr_io.save(ds, path, force=True)  # 例外なし


class TestIdempotency:
    """T95: 保存 → 読込 → 再保存でデータ変数がビット同一."""

    def test_resave_identical(self, tmp_path):
        ds = make_dataset()
        first = tmp_path / "a.zarr"
        second = tmp_path / "b.zarr"
        zarr_io.save(ds, first)
        loaded = zarr_io.load(first)
        zarr_io.save(loaded, second)
        reloaded = zarr_io.load(second)
        np.testing.assert_array_equal(
            reloaded["pressure_complex"].values, ds["pressure_complex"].values
        )
