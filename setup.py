"""Setup script for Enterprise Risk Dashboard project."""

from setuptools import setup, find_packages

setup(
    name="risk-dashboard-capstone",
    version="1.0.0",
    description="Interactive Enterprise Risk Dashboard with Monte Carlo Simulation",
    author="Mezemir Neway Guchale",
    author_email="gumezemir@gmail.com",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "pyyaml>=5.4.0",
        "streamlit>=1.20.0",
        "plotly>=5.0.0",
    ],
)
