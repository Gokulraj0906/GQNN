from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="GQNN",
    version="1.7.0",
    author="GokulRaj S",
    author_email="gokulsenthil0906@gmail.com",
    description=(
        "Quantum machine learning made simple: quantum neural networks, variational "
        "classifiers/regressors and quantum SVMs with a scikit-learn-style API."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/gokulraj0906/GQNN",
    license="GPL-3.0-only",
    license_files=["LICENSE"],
    packages=find_packages(exclude=["GQNN.test", "GQNN.test.*"]),
    install_requires=[
        "numpy>=1.23",
        "pandas>=1.5",
        "scikit-learn>=1.2",
        "scipy>=1.9",
        "qiskit>=1.2,<3",
        "qiskit-machine-learning>=0.8,<1.0",
        "qiskit-aer>=0.14",
        "matplotlib>=3.6",
        "pylatexenc>=2.10",
        "torch>=2.0",
        "tqdm>=4.60",
    ],
    extras_require={
        "ibm": ["qiskit-ibm-runtime>=0.20"],
        "excel": ["openpyxl>=3.0"],
        "linux": ["fireducks"],
        "test": ["pytest>=7", "openpyxl>=3.0"],
    },
    keywords=[
        "quantum computing",
        "quantum neural networks",
        "QNN",
        "QSVM",
        "variational quantum classifier",
        "quantum machine learning",
        "machine learning",
        "qiskit",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Education",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires=">=3.9",
    project_urls={
        "Documentation": "https://www.gokulraj.tech/GQNN/docs",
        "Source": "https://github.com/gokulraj0906/GQNN",
        "Bug Reports": "https://github.com/gokulraj0906/GQNN/issues",
        "Changelog": "https://github.com/gokulraj0906/GQNN/blob/master/CHANGELOG.md",
    },
)
