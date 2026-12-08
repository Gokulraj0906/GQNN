# Releasing GQNN to PyPI

This guide covers building GQNN, testing it on TestPyPI and publishing it to PyPI with `twine`.
It uses version **1.7.0** as the example. For a later release, use that version number instead.

Commands are written for **PowerShell on Windows**. On Linux or macOS they are the same, except where noted.

---

## Contents

1. [What's in 1.7.0](#1-whats-in-170)
2. [One-time setup](#2-one-time-setup)
3. [Pre-release checklist](#3-pre-release-checklist)
4. [Build the package](#4-build-the-package)
5. [Check the package](#5-check-the-package)
6. [Rehearse on TestPyPI](#6-rehearse-on-testpypi)
7. [Publish to PyPI](#7-publish-to-pypi)
8. [Tag and create the GitHub release](#8-tag-and-create-the-github-release)
9. [Publishing automatically with GitHub Actions](#9-publishing-automatically-with-github-actions)
10. [After the release](#10-after-the-release)
11. [Troubleshooting](#11-troubleshooting)
12. [Quick reference](#12-quick-reference)

---

## 1. What's in 1.7.0

1.7.0 is a stability release. The complete list of changes is in [CHANGELOG.md](CHANGELOG.md).

| Area | Change |
|---|---|
| New simple API | `QuantumModel`: one estimator for all seven algorithms, with automatic preprocessing, restarts and save/load. `train_from_csv()` trains and evaluates straight from a CSV file. |
| Installation | Removed the dependency `qiskit-quantum-kernel`, which does not exist on PyPI. Before this, installing 1.6.0 from source failed. `python_requires` is now `>=3.9`, so Python 3.13.1 and later can install it. |
| Qiskit compatibility | Works with Qiskit 1.x and 2.x and with qiskit-machine-learning 0.8 and 0.9. Before this, the EstimatorQNN and SamplerQNN models could not be created on 0.9. |
| Save / load | Every model now saves and loads ready to predict. Before this, `load_model` crashed for SamplerQNN, VQC and both regressors. |
| Reproducibility | The same `seed` gives the same result. QSVC and QSVR use an exact kernel. |
| Accuracy (examples) | QSVC 0.42 → 0.96, QSVR R² -0.01 → 0.94, VQC on iris 0.38 → 0.82, EstimatorQNN classifier 0.50 → 0.78. |
| Speed | The layer-based QNN simulates all samples in one batched call. Its example runs about 11x faster (90 s instead of more than 15 minutes). |
| Import | `import GQNN` is instant and no longer prints banners or changes logging, warnings or the matplotlib backend. |
| Tests | 25 pytest tests: `pip install -e ".[test]"`, then `pytest`. |
| Metadata | SPDX license `GPL-3.0-only`. The old metadata said MIT, which did not match `LICENSE`. |

**Breaking changes for users:**

- `QuantumNeuralNetwork_Basic_CPU.load_model()` now returns the network instead of a dict.
  Dict-style access still works but is deprecated.
- VQC models saved with 1.6 cannot be loaded. Users need to retrain and save them again.

---

## 2. One-time setup

### 2.1 Accounts

You need an account on both sites. They are separate and do not share logins or tokens.

- **PyPI**: <https://pypi.org/account/register/>
- **TestPyPI**: <https://test.pypi.org/account/register/>

Both sites require two-factor authentication before you can upload.

### 2.2 API tokens

Uploads use API tokens, not your password.

1. Go to PyPI → *Account settings* → *API tokens* → *Add API token*.
   - Choose *Scope: Project: GQNN*. If the project does not exist on that site yet, choose *Entire account*
     for the first upload, then replace it with a project-scoped token.
2. Do the same on TestPyPI.
3. Copy each token when it is shown. It starts with `pypi-` and is shown only once.

### 2.3 Store the tokens in `.pypirc` (optional)

Without this file, `twine` asks for credentials each time. In that case, type `__token__` as the username and paste
the token as the password.

To avoid typing them, create `%USERPROFILE%\.pypirc` on Windows (`~/.pypirc` on Linux or macOS):

```ini
[distutils]
index-servers =
    pypi
    testpypi

[pypi]
username = __token__
password = pypi-YOUR-PYPI-TOKEN

[testpypi]
repository = https://test.pypi.org/legacy/
username = __token__
password = pypi-YOUR-TESTPYPI-TOKEN
```

> **Keep this file private.** Never commit it or paste it anywhere. If a token leaks, delete it on the site
> straight away and create a new one.

### 2.4 Release tools

Install the tools into the virtual environment you release from:

```powershell
python -m pip install --upgrade pip build twine
```

---

## 3. Pre-release checklist

Run every command in this guide from the repository root (the folder that contains `setup.py`).

### 3.1 Version number

The version appears in **two places**, and both must match:

| File | Line |
|---|---|
| `setup.py` | `version="1.7.0",` |
| `GQNN/__init__.py` | `__version__ = "1.7.0"` |

Check both:

```powershell
Select-String -Path setup.py, GQNN/__init__.py -Pattern 'version'
```

PyPI never accepts the same version number twice, even if you delete a release. Every upload needs a new number.

### 3.2 Changelog

In [CHANGELOG.md](CHANGELOG.md), replace `## [1.7.0] - Unreleased` with the release date, for example
`## [1.7.0] - 2026-12-08`.

### 3.3 Tests

```powershell
python -m pip install -e ".[test]"
```

```powershell
python -m pytest
```

All 25 tests must pass.

### 3.4 Examples (recommended)

Run the quick-start example, and any others you changed:

```powershell
python GQNN/examples/quickstart.py
```

On Windows, if an example crashes with `UnicodeEncodeError` while its output goes to a file, set
`$env:PYTHONIOENCODING = "utf-8"` first. This affects only redirected output, not the package itself.

### 3.5 Commit

Commit everything that belongs in the release, including the version bump and changelog date, and push to `master`.
The release must be built from committed code, so that the Git tag matches exactly what is on PyPI.

```powershell
git status
```

`git status` should show nothing to commit before you build.

---

## 4. Build the package

Delete old build output first. Otherwise old files in `dist/` get uploaded too.

```powershell
Remove-Item -Recurse -Force dist, build, GQNN.egg-info -ErrorAction SilentlyContinue
```

```powershell
python -m build
```

This creates two files in `dist/`:

| File | What it is |
|---|---|
| `gqnn-1.7.0-py3-none-any.whl` | The wheel: what `pip install GQNN` installs. |
| `gqnn-1.7.0.tar.gz` | The source distribution. |

The file names are lowercase (`gqnn`). This is normal. PyPI treats `GQNN` and `gqnn` as the same project.

`dist/`, `build/` and `GQNN.egg-info/` are already in `.gitignore`.

---

## 5. Check the package

### 5.1 Metadata and README

```powershell
python -m twine check dist/*
```

Both files must show `PASSED`. This confirms that the README will display correctly on the PyPI project page.

### 5.2 Contents of the wheel

```powershell
python -m zipfile -l (Get-ChildItem dist/*.whl).FullName
```

The wheel should contain:

- `GQNN/__init__.py`, `GQNN/quantum_model.py` and `GQNN/utils.py`
- `GQNN/data/` (`dataset.py`, `pca.py`, `rfe.py`)
- `GQNN/models/` (`_base.py`, `classification_model.py`, `regression_model.py`, `qsvm.py`, `qnn.py`, `data_split.py`)
- `GQNN/validation/`
- `gqnn-1.7.0.dist-info/licenses/LICENSE`

Tests and examples are **not** included, on purpose. Tests are excluded in `setup.py`, and `examples` is not a
Python package.

### 5.3 Install the wheel in a clean environment

This catches missing files and missing dependencies before your users do.

```powershell
python -m venv $env:TEMP\gqnn-check
```

```powershell
& $env:TEMP\gqnn-check\Scripts\python.exe -m pip install (Get-ChildItem dist/*.whl).FullName
```

```powershell
& $env:TEMP\gqnn-check\Scripts\python.exe -c "import GQNN; print(GQNN.__version__); from GQNN import QuantumModel; from sklearn.datasets import load_iris; X, y = load_iris(return_X_y=True); print(QuantumModel(task='classification').fit(X[::3], y[::3]).score(X[1::3], y[1::3]))"
```

It should print `1.7.0` followed by an accuracy around 0.9.

On Linux or macOS, the Python executable is `$TMPDIR/gqnn-check/bin/python`.

---

## 6. Rehearse on TestPyPI

TestPyPI is a separate sandbox copy of PyPI. Uploading there first lets you check the project page and the
`pip install` path without affecting real users.

### 6.1 Upload

```powershell
python -m twine upload --repository testpypi dist/*
```

Then open <https://test.pypi.org/project/GQNN/> and check that:

- the README renders,
- the version is 1.7.0,
- the license shows GPL-3.0-only,
- the links in the sidebar work.

### 6.2 Install from TestPyPI

TestPyPI does not host the dependencies (Qiskit, torch and so on). Get the package from TestPyPI and its
dependencies from real PyPI:

```powershell
python -m venv $env:TEMP\gqnn-testpypi
```

```powershell
& $env:TEMP\gqnn-testpypi\Scripts\python.exe -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ GQNN==1.7.0
```

Then run the same import check as in [5.3](#53-install-the-wheel-in-a-clean-environment).

**If something is wrong:** fix it, increase the version (for example to `1.7.1`, or to a pre-release such as `1.7.0rc1`),
then rebuild and upload again. TestPyPI also refuses to accept the same version twice.

---

## 7. Publish to PyPI

> **Upload only once.** If you use the GitHub Actions workflow ([section 9](#9-publishing-automatically-with-github-actions)),
> publishing the GitHub release already uploads to PyPI. In that case, skip this section.
> Doing both makes the second upload fail with `File already exists`.

```powershell
python -m twine upload dist/*
```

Then check that:

- <https://pypi.org/project/GQNN/> shows version 1.7.0, and
- a fresh install works (PyPI's CDN can take a few minutes to update):

```powershell
python -m venv $env:TEMP\gqnn-pypi
```

```powershell
& $env:TEMP\gqnn-pypi\Scripts\python.exe -m pip install --no-cache-dir GQNN==1.7.0
```

Then run the import check from [5.3](#53-install-the-wheel-in-a-clean-environment) with this environment's Python.

**Releases cannot be replaced.** If a published release is broken, *yank* it on PyPI (*Manage* → *Releases* →
*Options* → *Yank*) and publish a fixed `1.7.1`. A yanked release stays available to anyone who pinned
`==1.7.0`, but `pip install GQNN` no longer picks it.

---

## 8. Tag and create the GitHub release

Earlier releases used tags of the form `v1.6.0`. Keep that format:

```powershell
git tag -a v1.7.0 -m "GQNN 1.7.0"
```

```powershell
git push origin v1.7.0
```

Then create the release on GitHub: *Releases* → *Draft a new release*. Choose tag `v1.7.0`, use the title
`GQNN 1.7.0`, and paste the 1.7.0 section of [CHANGELOG.md](CHANGELOG.md) as the description.
Attaching the two files from `dist/` is optional.

Publishing this release triggers the workflow in section 9.

---

## 9. Publishing automatically with GitHub Actions

The repository already contains [.github/workflows/pypi-publish.yml](.github/workflows/pypi-publish.yml).
When a GitHub release is **published**, the workflow:

1. checks out the tagged code,
2. runs `python -m build`,
3. runs `twine upload dist/*`, using the repository secret `PYPI_API_TOKEN`.

### To use it

1. On GitHub, open *Settings* → *Secrets and variables* → *Actions* → *New repository secret*.
   Name it `PYPI_API_TOKEN` and paste your PyPI token as the value.
2. Do [section 3](#3-pre-release-checklist), then [sections 4–6](#4-build-the-package) locally as a rehearsal.
3. Skip section 7, and publish the GitHub release as described in [section 8](#8-tag-and-create-the-github-release).
4. Follow the run under the repository's *Actions* tab, then check PyPI as described in section 7.

### Suggested improvement (optional)

The workflow does not run the tests or `twine check` before uploading. To add both, insert these steps before
*Publish to PyPI*:

```yaml
      - name: Check package
        run: twine check dist/*

      - name: Run tests
        run: |
          pip install "dist/$(ls dist | grep .whl)[test]"
          pytest GQNN/test
```

PyPI also supports [Trusted Publishing](https://docs.pypi.org/trusted-publishers/), which removes the need
to store a token in GitHub. You can switch to it at any time.

---

## 10. After the release

1. Add a new empty section at the top of [CHANGELOG.md](CHANGELOG.md):

   ```markdown
   ## [1.8.0] - Unreleased
   ```

2. Optionally, move the version in `setup.py` and `GQNN/__init__.py` to the next development version
   (for example `1.8.0.dev0`). Then a build made by mistake cannot be confused with 1.7.0.
3. Delete the temporary virtual environments:

   ```powershell
   Remove-Item -Recurse -Force $env:TEMP\gqnn-check, $env:TEMP\gqnn-testpypi, $env:TEMP\gqnn-pypi -ErrorAction SilentlyContinue
   ```

---

## 11. Troubleshooting

| Error | Cause and fix |
|---|---|
| `400 File already exists` | This version is already on the site, or `dist/` still contains old builds. Increase the version, delete `dist/`, then rebuild. Each version can be uploaded only once. |
| `403 Invalid or non-existent authentication information` | Wrong token, or a PyPI token used on TestPyPI (or the other way round). The username must be exactly `__token__`. |
| `403 The user isn't allowed to upload to project 'GQNN'` | The token is scoped to a different project, or your account is not an owner or maintainer of GQNN. |
| `twine check` fails on `long_description` | A syntax error in `README.md`. Fix it so it renders on GitHub, then rebuild. |
| `InvalidDistribution: Invalid distribution metadata` or license errors | `setuptools` or `twine` is out of date. Run `python -m pip install --upgrade build twine setuptools`, then rebuild. |
| `pip install` from TestPyPI cannot find `qiskit` or `torch` | You left out `--extra-index-url https://pypi.org/simple/` (see [6.2](#62-install-from-testpypi)). |
| Users on Python 3.8 cannot install | Expected: 1.7.0 requires Python 3.9 or later. |
| `UnicodeEncodeError` when running examples | Windows console encoding with redirected output. Set `$env:PYTHONIOENCODING = "utf-8"`. |
| PyPI still shows the old version | CDN caching. Wait a few minutes, or use `pip install --no-cache-dir GQNN==1.7.0`. |

---

## 12. Quick reference

These are the steps for a manual release, after the checklist in section 3 is done and committed.

```powershell
Remove-Item -Recurse -Force dist, build, GQNN.egg-info -ErrorAction SilentlyContinue
```

```powershell
python -m build
```

```powershell
python -m twine check dist/*
```

```powershell
python -m twine upload --repository testpypi dist/*
```

```powershell
python -m twine upload dist/*
```

```powershell
git tag -a v1.7.0 -m "GQNN 1.7.0"
```

```powershell
git push origin v1.7.0
```

If you release through GitHub Actions instead, skip the two `twine upload` commands to PyPI. Publishing the GitHub
release for tag `v1.7.0` uploads it for you.
