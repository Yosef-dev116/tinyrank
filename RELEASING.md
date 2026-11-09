# Releasing tinyrank

Publishing uses PyPI Trusted Publishing. No API token is stored anywhere. GitHub proves its identity to PyPI for each release.

The workflow is `.github/workflows/publish.yml`. It runs when you publish a GitHub release.

## One-time setup

1. Create an account at https://pypi.org and turn on two-factor authentication.
2. Go to https://pypi.org/manage/account/publishing/ and add a pending publisher with these values:
   - PyPI project name: `tinyrank`
   - Owner: `Yosef-dev116`
   - Repository name: `tinyrank`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
3. In the GitHub repository, go to Settings, then Environments. Create an environment named `pypi`. You can add yourself as a required reviewer so every publish needs your click.

A pending publisher reserves the name `tinyrank` only when the first upload succeeds. Publish soon after you set it up.

## Before each release

1. Make sure CI is green on `main`.
2. Check that `version` in `pyproject.toml` matches the tag you plan to create. For 0.1.0 the tag is `v0.1.0`.
3. Build and check locally:

   ```
   .venv/bin/python -m build
   .venv/bin/twine check dist/*
   ```

   Do not run `twine upload`. The workflow does the upload.

## Publish to PyPI

1. Push all commits to `main`.
2. On GitHub, open Releases and click "Draft a new release".
3. Create the tag `v0.1.0` on `main`. Set the title to `v0.1.0`.
4. Click "Publish release".
5. Open the Actions tab and watch the "Publish" workflow. If you set required reviewers, approve the `pypi` environment.
6. When it finishes, check https://pypi.org/project/tinyrank/ and run `pip install tinyrank` in a fresh venv.

PyPI never lets you upload the same version twice. To fix a mistake, bump the version (for example to 0.1.1) and release again.

## Optional: try TestPyPI first

TestPyPI is a separate practice server. It needs its own account and its own pending publisher.

1. Create an account at https://test.pypi.org.
2. Add a pending publisher at https://test.pypi.org/manage/account/publishing/ with the same values as above. Use the environment name `testpypi`.
3. Create a copy of `publish.yml` for TestPyPI. Change the environment to `testpypi` and add this line under `with:` in the publish step:

   ```
   repository-url: https://test.pypi.org/legacy/
   ```

4. Run it from a release or add `workflow_dispatch` to the triggers and start it by hand.
5. Install from TestPyPI to check it:

   ```
   pip install --index-url https://test.pypi.org/simple/ --no-deps tinyrank
   ```

## Making the repository public

The repository is private now. PyPI shows the project page and links to your GitHub URLs. Make the repository public before or when you release, or the links on PyPI will not work for readers.
