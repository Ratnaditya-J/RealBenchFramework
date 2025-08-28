#!/usr/bin/env python3
"""
Setup script for RealBenchFramework
A generic, modular evaluation framework for AI benchmarking
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

setup(
    name="realbenchframework",
    version="1.0.0",
    author="RealBench Team",
    author_email="contact@realbench.org",
    description="A generic, modular evaluation framework for AI benchmarking",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/RealBench/RealBenchFramework",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Testing",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.9.0",
        "transformers>=4.20.0",
        "requests>=2.25.0",
        "numpy>=1.21.0",
        "tqdm>=4.60.0",
    ],
    extras_require={
        "openai": ["openai>=1.0.0"],
        "datasets": ["datasets>=2.0.0"],
        "web": ["streamlit>=1.28.0", "plotly>=5.0.0", "pandas>=1.3.0"],
        "dev": ["pytest>=6.0.0", "black>=21.0.0", "flake8>=3.9.0"],
        "all": [
            "openai>=1.0.0",
            "datasets>=2.0.0", 
            "streamlit>=1.28.0",
            "plotly>=5.0.0",
            "pandas>=1.3.0",
            "pytest>=6.0.0",
            "black>=21.0.0",
            "flake8>=3.9.0"
        ]
    },
    entry_points={
        "console_scripts": [
            "realbenchframework=framework.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "framework": ["*.json", "*.yaml", "*.yml"],
    },
)
