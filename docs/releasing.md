# Releasing

For maintainers. Pushing a version tag publishes the container image
([`container.yml`](../.github/workflows/container.yml)); everything else is
manual.

## Before the first release

1. **Enable the repository in Zenodo.** This has to happen **before** the
   GitHub release is created: Zenodo only archives releases published after the
   repository was enabled. Log in to <https://zenodo.org> with a GitHub account
   that administers the repository, open *Settings → GitHub*, press *Sync now*
   and switch on `climate-federation/ClimateEval`. If the repository is not
   listed, an owner of the `climate-federation` organization has to grant
   Zenodo access first.

Zenodo takes the metadata of the archive from [`CITATION.cff`](../CITATION.cff).

## Every release

1. **Prepare the release in a pull request.**
   - Set `version` in [`pyproject.toml`](../pyproject.toml) and in
     [`CITATION.cff`](../CITATION.cff) (top level, not in
     `preferred-citation`). A test checks that they agree.
   - Set `date-released` in `CITATION.cff` to the day of the release
     (`YYYY-MM-DD`).
   - Rename the section *Unreleased* of [`CHANGELOG.md`](../CHANGELOG.md) to the
     version and the date, and add a new, empty *Unreleased* section.
2. **Merge it** once all checks, including *Container image*, have passed.
3. **Create the tag** on the merge commit and push it:

   ```bash
   git switch main && git pull
   git tag -a v1.2.3 -m "ClimateEval 1.2.3"
   git push origin v1.2.3
   ```

   The tag has to be `v` plus the version in `pyproject.toml`, otherwise the
   workflow fails. It builds and tests the image, and publishes it as
   `ghcr.io/climate-federation/climateeval:1.2.3` and, unless it is a
   pre-release such as `1.2.3rc1`, as `latest`.
4. **Create the GitHub release** for the tag, with the section of the changelog
   as description. Zenodo archives it within a few minutes.

## After the first release

1. **Make the container image public.** GitHub creates new packages as private:
   open the package in the *Packages* of the organization, then *Package
   settings → Change visibility*. Check it with a `docker pull` without login.
2. **Add the concept DOI.** Zenodo assigns a DOI to every version and a
   *concept DOI* that always leads to the latest one (on the Zenodo record:
   *Cite all versions?*). Add the concept DOI
   - to `README.md`, as a badge and in *Citing ClimateEval*,
   - to `CITATION.cff`, as the top-level field `doi`.

   It does not change with later releases.
