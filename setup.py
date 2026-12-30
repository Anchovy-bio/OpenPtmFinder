"""Packaging configuration for OpenPtmFinder."""

from pathlib import Path

from setuptools import setup


HERE = Path(__file__).resolve().parent


def read_version() -> str:
    """Read the package version without importing OpenPtmFinder."""
    candidates = (
        HERE / "openptmfinder" / "version.py",
        HERE / "version.py",
    )
    for version_file in candidates:
        if version_file.is_file():
            namespace = {}
            exec(version_file.read_text(encoding="utf-8"), namespace)
            return namespace["__version__"]
    raise FileNotFoundError(
        "version.py was not found in openptmfinder/ or next to setup.py"
    )


description = (
    "Open-search PTM identification, quantification, "
    "and statistical analysis"
)

readme = HERE / "README.md"

setup(
    name="OpenPtmFinder",
    version=read_version(),
    author="Annyshka",
    author_email="kopeykina.00@bk.ru",
    description=description,
    long_description=(
        readme.read_text(encoding="utf-8") if readme.exists() else description
    ),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    url="https://github.com/Anchovy-bio/OpenPtmFinder/",
    python_requires=">=3.10,<3.12",

    packages=[
        "openptmfinder",
        "openptmfinder.data",
    ],
    include_package_data=True,
    package_data={
        "openptmfinder.data": [
            "*.csv",
            "*.fasta",
            "*.xml",
            "*.ini",
            "*.txt"
        ],
    },

    install_requires=[
        "deeplc==2.2.38",
        "tensorflow>=2.11,<2.15",
        "numpy>=1.24,<2",
        "pandas>=1.5,<2",
        "scipy>=1.9,<1.14",
        "pyteomics>=4.6",
        "plotly>=5",
        "statsmodels>=0.14",
        "tqdm>=4.64",
        "pyvis>=0.3",
        "beautifulsoup4>=4.11",
        "biopython>=1.80",
        "edlib>=1.2.7",
        "matplotlib>=3.7,<4",
        "networkx>=2.8",
        "requests>=2.28",
        "pyarrow>=12",
    ],
    entry_points={
        "console_scripts": ["OpenPtmFinder=openptmfinder.main:main"]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Operating System :: OS Independent",
    ],
)