# Portable trial export

`rlebench export-trial` writes a versioned JSON snapshot of one Harbor trial:

```bash
rlebench export-trial jobs/path/to/job/trial > trial-export.json
rlebench export-trial jobs/path/to/job/trial \
  --hash-file agent/trajectory.json --hash-file artifacts/submission.py > trial-export.json
```

The file arguments are optional, relative to the trial directory, and must be
regular files without symlink components. Hashes are SHA-256 of the bytes read
at export time; they do not prove those bytes were used during evaluation.
File names are included, but file contents are not. No files are hashed by
default, and the list does not claim to be a complete artifact inventory.

The export is a convenience mapping, not a signed attestation, an official
leaderboard result, or proof of an independent evaluation. It is not a new
scoring format. Export completed, quiescent jobs: live files can change between
reads. Review the output and file names before sharing; even allowlisted names,
model identifiers, metric names and values may be sensitive. Do not export
hidden verifier data, secrets, or private artifacts without authorization.

## Version 1 fields and sources

| Section | Source and interpretation |
| --- | --- |
| `job` | Parent job `result.json` and `config.json`: ID, declared total trials, attempts and retry settings. Missing parent records remain null. |
| `trial` | Trial `result.json`: ID, name and timestamps. Status and failure type use the same interpretation as `rlebench summarize`, including unverified step failures. They are derived, not independent verification. |
| `task` | Trial result's task name, source and Harbor `task_checksum`, plus selected recorded task config fields. The checksum is passed through as recorded; its coverage depends on Harbor and the staged task. It is not a repository commit, a separately identified verifier, or proof of image contents. |
| `agent` | Recorded agent name, version, model identity and a narrow allowlist of trial configuration. Environment variables, arbitrary kwargs, paths, endpoints and credentials are deliberately omitted. |
| `execution` | Selected recorded timeout multipliers, resource overrides, verifier settings and resolved verifier environment mode. Overrides are not necessarily the effective task limits. Multi-step verifier modes may not be recorded. |
| `outcome` | Numeric verifier rewards and numeric report metrics, using the summary's final-step selection rules; `gated` comes from the selected reward file. These are recorded outcomes, not recalculated scores. The trial result's embedded reward takes precedence over a reward file. |
| `files` | Explicitly requested file paths, sizes and hashes at export time. |
| `unavailable` | Fields not established by these records. A null means unknown or not exported, **not** that a value does not exist or is private. |

All listed keys remain present when their source is absent, with null values;
`outcome.metrics` and `files` may be empty. Do not interpret missing metrics
as zero. This export does not infer the source revision from the current Git
checkout, image digest from a mutable image tag, seeds from the task source, or
an aggregation method from a single trial. It does not export full configs or
logs, which can contain credentials or private information. The task config
`ref`, if present, may itself be a mutable name rather than a digest.

## Provenance gaps

Harbor records a task checksum and agent version for trials that reached result
creation, and may record retry configuration and trial failures. It does not
follow that the record identifies the benchmark repository revision, built
container image, all dependencies, hidden seed policy, scoring implementation,
or an individual leaderboard aggregate. Those require additional run-time
capture or a separately published manifest. No completed public task01/L1
fixture was available in the issue discussion when this mapping was written;
tests exercise synthetic records serialized by the pinned Harbor models, not
an actual completed evaluation. Validation against a real run remains
necessary before claiming interoperability.

For job-level means and all discovered trial outcomes, use `rlebench summarize`.
Its `summary.json` is a different schema and its aggregation should not be
inferred from this single-trial export.
