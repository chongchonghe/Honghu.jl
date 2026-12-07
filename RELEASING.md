# Releasing Honghu.jl

A release is a published GitHub release with a tag `vX.Y.Z`. Zenodo archives every published release of the repository automatically, gives it a DOI, takes the record's metadata (title, author, description, keywords, license) from `CITATION.cff`, and records the tag name as its version: v0.1.0 was archived as `v0.1.0`. The tag must therefore match the version in `Project.toml` and `CITATION.cff`. There is no `.zenodo.json`; Zenodo would use it instead of `CITATION.cff` if there were, and it is needed only for funding, Zenodo communities or related identifiers.

## One-time setup

These steps need the maintainer's own accounts.

1. **Link Zenodo to GitHub.** Log in at <https://zenodo.org> with GitHub, or link GitHub to an existing Zenodo account under *Profile → Linked accounts*.
2. **Enable the repository.** At <https://zenodo.org/account/settings/github/>, find `chongchonghe/Honghu.jl` and turn its switch on. Zenodo archives only releases published *after* this; a release published before it is not picked up.
3. **Add the ORCID.** Add `orcid: "https://orcid.org/XXXX-XXXX-XXXX-XXXX"` to the author in `CITATION.cff`, and link the ORCID to the Zenodo profile as well, so that the record is attributed.

## Each release

1. **Choose the version**, following [Semantic Versioning](https://semver.org/). Before 1.0, a breaking change raises the minor version (`0.1.0` to `0.2.0`), anything else the patch version.
2. **Write it in two places**: `version` in `Project.toml` and `version` in `CITATION.cff`. `test/test_metadata.jl` fails if they differ.
3. **Check**:

   ```bash
   uvx --from cffconvert cffconvert --validate -i CITATION.cff   # the metadata Zenodo will read
   uvx --from cffconvert cffconvert -f zenodo -i CITATION.cff    # ... and what Zenodo will make of it
   julia --project=. -t 4 test/runtests.jl
   julia --project=. docs/make.jl
   ```

4. **Commit and push** to `main`, and wait for both CI workflows (Tests, Docs) to pass.
5. **Publish the release**, with `next-release.md` as its notes. First complete the file: read the commits since the previous release, bodies included (a squash commit's body is its pull request's description, with a section on the effect on results), and add every change a user would notice that is not there yet, above all a change of results or defaults, with how to get the old behaviour back. Leave out internal commits (`CLAUDE.md`, notes, CI).

   ```bash
   v=0.2.0
   prev=$(git describe --tags --abbrev=0 --match 'v*' main)   # the previous release tag
   git log --no-merges "$prev..main"                           # what next-release.md must cover
   sed -n '/^## /,$p' next-release.md > /tmp/notes-$v.md        # the file without its title and preamble
   gh release create v$v --target main --title "Honghu.jl v$v" --notes-file /tmp/notes-$v.md --generate-notes
   ```

   `--generate-notes` appends GitHub's generated notes (pull requests merged since the previous release, if any, and a link comparing the two tags) after ours. Do not mark the release as a draft: Zenodo archives published releases. Then reset `next-release.md` to its title and preamble, with the new version in "The changes since vX.Y.Z", and commit.
6. **Check the record.** Within a few minutes the release appears at <https://zenodo.org/account/settings/github/repository/chongchonghe/Honghu.jl> with a DOI. If it failed, the *Errors* panel there says why; it is usually the metadata. Fix the metadata, then publish a new patch release.

## After the first release

Zenodo issues two DOIs: one for the version just archived, and a *concept DOI* that always resolves to the latest version. Cite the concept DOI unless a specific version matters.

Done after v0.1.0 (2026-10-23), whose record is <https://zenodo.org/records/23569082> (version DOI `10.5281/zenodo.23569082`): the concept DOI, `10.5281/zenodo.23569081`, is in `CITATION.cff` as `doi` and in a badge at the top of `README.md`. Zenodo ignores `doi` when it reads `CITATION.cff` (`cffconvert -f zenodo` drops it), so it does not clash with the new DOI each release gets. Nothing needs to change for later releases.

## If Honghu is registered in Julia's General registry

Registration is a separate step (comment `@JuliaRegistrator register` on a commit). Once the package is registered, a version becomes public through the registry, and the TagBot GitHub Action creates the GitHub release and tag for it, which Zenodo then archives as above. Steps 1 to 4 still apply; step 5 becomes the registration comment. Neither JuliaRegistrator's app nor TagBot is set up yet.
