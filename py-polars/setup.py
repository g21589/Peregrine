"""
Adds the metadata of a `polars` distribution to the wheel.

Peregrine installs its own `polars` package. Other packages depend on `polars` or ask
for its version. Without the metadata, pip would install Polars itself for them, over
the files of Peregrine.
"""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel

SOURCE = Path(__file__).parent / "src"


class BdistWheel(bdist_wheel):
    """Builds a wheel that also has the files of `src/polars-*.dist-info`."""

    def write_wheelfile(self, *args: object, **kwargs: object) -> None:
        """Add the files before the wheel is packed."""
        super().write_wheelfile(*args, **kwargs)
        # A wheel can only have one `.dist-info` directory at the top.
        site_packages = Path(self.bdist_dir) / self.data_dir / "purelib"
        for metadata in SOURCE.glob("polars-*.dist-info"):
            shutil.copytree(metadata, site_packages / metadata.name, dirs_exist_ok=True)


setup(cmdclass={"bdist_wheel": BdistWheel})
