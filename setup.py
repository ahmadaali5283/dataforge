"""setup.py for dataforge package."""

from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="dataforge",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A scikit-learn-style data cleaning and EDA package for tabular CSV datasets.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/dataforge",
    packages=find_packages(exclude=["tests*", "notebooks*", "app*", "data*"]),
    python_requires=">=3.9",
    install_requires=[
        "pandas>=2.0",
        "numpy>=1.24",
        "scikit-learn>=1.3",
        "rapidfuzz>=3.0",
    ],
    extras_require={
        "profiling": ["ydata-profiling>=4.6"],
        "app": ["streamlit>=1.30"],
        "dev": [
            "pytest>=7.4",
            "pytest-cov>=4.0",
        ],
        "all": [
            "ydata-profiling>=4.6",
            "streamlit>=1.30",
            "pytest>=7.4",
            "pytest-cov>=4.0",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="data-cleaning eda machine-learning pandas scikit-learn",
)
