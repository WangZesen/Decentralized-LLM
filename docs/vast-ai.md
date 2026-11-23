# A100 tuning on Vast.ai

The Docker image contains Python 3.14, the locked production dependencies, the host
C/C++ compilers needed by PyTorch/Triton, and the project's source and tracked
configurations. It downloads a tuning specification, prepares or reuses its token
cache, and runs the existing local tuning controller. Specifications can come from
HTTPS or private Cloudflare R2; optional R2 uploads retain progress and final results.
A separate data image can hold
a prepared cache for reuse across runtime versions and experiments. SSH remains
available to inspect logs and retrieve results after the sweep completes or fails.

## Build and publish the image

Build from the repository root on an x86-64 machine:

```bash
docker build --platform linux/amd64 -t decentralized-llm:a100-cu130 .
docker run --rm decentralized-llm:a100-cu130 decentralized-llm --help
```

The build uses `uv.lock` and excludes development dependencies, local environments,
datasets, runs, credentials, and package-download caches. CUDA libraries come from
the pinned PyTorch dependencies; a full CUDA development toolkit is unnecessary.
Do not run `uv sync` or source `scripts/environment.sh` in the container: the installed
environment is already on `PATH`, and that script would create another environment.

Publish a versioned tag to a registry accessible by Vast, using your own account:

```bash
docker tag decentralized-llm:a100-cu130 ghcr.io/YOUR_ACCOUNT/decentralized-llm:a100-cu130-VERSION
docker push ghcr.io/YOUR_ACCOUNT/decentralized-llm:a100-cu130-VERSION
```

Authenticate to your chosen registry separately. Pin the image tag or digest in the
template so a restart uses the same software. Rebuild and publish a new image when
changing the code or bundled configurations. The startup path never installs or
upgrades dependencies.

## Reuse prepared caches through data images

Keep the runtime image and prepared data separately, then select one cache when
building the image used by Vast:

```text
runtime image: Python + CUDA dependencies + project code
data image:    token shards + tokenizer + checksummed manifest
                         ↓
tuning image:  runtime image + selected prepared cache at /opt/token-cache
```

The data image uses `scratch` and contains no Python or CUDA installation. The final
Dockerfile starts from the runtime image and copies the cache from the selected data
image. This is a multi-stage build; separate `FROM` statements alone do not combine
two images. Rebuilding the runtime does not require retokenizing the data. Build one
data image per desired cache size, and include only the selected cache in each tuning
image so unused variants do not consume the instance's disk budget.

### Prepare a cache of a chosen size

On the build machine, use the existing preparation command with a new cache path:

```bash
uv run --locked decentralized-llm prepare --no-local-config \
  -c configs/base.yaml -c configs/models/20m.yaml \
  -c configs/local-packed-8-20tpp.yaml \
  --set data.cache_dir=data/c4-train408076288 \
  --set data.prepare_train_tokens=408076288
```

Preparation needs CPU and network access, but no GPU. This recipe pins the dataset
and tokenizer revisions, keeps the existing preprocessing, and includes complete
validation. Choose another `data.prepare_train_tokens` value and a fresh destination
to produce another size. The request is rounded up to a multiple of context length,
then one trailing token is stored for next-token targets. At context length 128:

| Requested training tokens | Stored training tokens | Approximate cache TPP for the 20M model |
| ---: | ---: | ---: |
| 100,000,000 | 100,000,001 | 4.90 |
| 200,000,000 | 200,000,001 | 9.80 |
| 408,076,288 | 408,076,289 | 20.00 |

TPP here uses the model's exact 20,403,520 parameters and excludes validation.
Validation adds 197,411,296 tokens for the pinned full C4 split. Cache size and the
training budget are separate: a tuning spec still controls how many tokens each
trial processes. A larger cache is retained in full, so the sampler can select from
more tokens; using it for a shorter run does not reproduce sampling from a smaller
cache. Intentional training over multiple passes of a smaller cache must declare
that smaller `data.prepare_train_tokens` requirement in the tuning specification.

### Build the data image

The existing full 20M cache is already suitable. From the repository root:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.data \
  --build-arg RUNTIME_IMAGE=decentralized-llm:a100-cu130 \
  -t decentralized-llm-data:c4-train408076289-fullval-416190ac3687 \
  data/c4-20m-20tpp
```

The build context is the completed cache directory, not the repository or its parent
data directory. The builder checks the manifest and shard checksums before producing
the data-only image. Repeat with another prepared cache directory and a distinct tag.
Use the actual training token count and the manifest's `identity` in your tag; TPP
alone is ambiguous across models, and the identity distinguishes dataset/tokenizer
revisions and preprocessing. The example tag refers specifically to the existing
cache, whose identity begins `416190ac3687`.

### Compose the runtime and selected data

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.tuning \
  --build-arg RUNTIME_IMAGE=decentralized-llm:a100-cu130 \
  --build-arg DATA_IMAGE=decentralized-llm-data:c4-train408076289-fullval-416190ac3687 \
  -t zesenwang/decentralized-llm:a100-cu130-20m-20tpp .
```

Use this composed image in the Vast template. It sets
`TUNING_CACHE_DIR=/opt/token-cache`, and startup reads the cache directly without
copying it into the writable work directory or downloading it again. Startup checks
the cache against the resolved specification, including its revisions,
preprocessing, capacity, validation completeness, and checksums. A missing or
incompatible supplied cache fails with an error; it is not replaced automatically.
The capacity requirement is `data.prepare_train_tokens` when set, or the rounded
training budget otherwise. Keep a full validation cache for specifications that
request complete validation.

Always set `RUNTIME_IMAGE` to the runtime image without a bundled cache. Building
on an already composed image retains its old cache layer even when another cache
replaces the same files, increasing disk usage.

The selected path is frozen with the experiment inputs. Changing `TUNING_CACHE_DIR`
later does not replace an existing study's data; use a fresh work directory for a new
selection. The ordinary runtime image still prepares data automatically when this
variable is absent. You may also set it to an absolute path to an existing read-only
bind-mounted cache when running Docker locally.

Tag and push the composed image using the same registry procedure above. Push the
separate data image as well if future builds will run on another machine. Use pinned
registry digests for repeatable composition. Vast only needs the resulting composed
image to run the sweep; it does not start a second data container. Recheck the
unpacked image size for each selected cache, since larger token counts still count
toward the 10 GB disk target.

## Configure the Vast template

Use these template settings:

| Setting | Value |
| --- | --- |
| Docker image | `zesenwang/decentralized-llm:a100-cu130-20m-20tpp` or its published digest |
| Launch mode | SSH |
| On-start script | `start-tuning --background` |
| Disk allocation | 10 GB target; check the validation section below |
| Environment | `TUNING_SPEC_URL=https://.../tuning.yaml`, or the R2 settings below |

Vast's SSH launch mode replaces the image's entrypoint and command. Its On-start
script invokes the image's launcher explicitly, which detaches the sweep and returns
without blocking SSH setup. Do not enable a read-only container root: Vast's SSH setup
writes its own files. See [Vast template settings](https://docs.vast.ai/guides/templates/template-settings).

The image generates missing SSH host keys when Vast invokes `/usr/sbin/sshd`,
before the server starts. Each new container gets its own keys; container restarts
preserve them. This works even when Vast bypasses the image's entrypoint and runs
SSH before the On-start script. No private host keys are bundled in the image.

If an older image logs `sshd: no hostkeys available -- exiting`, SSH never started.
Opening additional ports or replacing your client key will not fix that error.
Use the corrected image digest below when creating a replacement instance; changing
a tag in the template does not update an existing container. Keep SSH launch mode
and `start-tuning --background` as the On-start script.

Select an **x86-64 A100** host with CUDA 13.0 support and NVIDIA Linux driver
**580.65.06 or newer**. A100 PCIe and SXM4, including 40 GB and 80 GB variants, share
compute capability 8.0 and use the same image. Available memory still limits the
workload; a successful run on an 80 GB card does not establish a 40 GB memory budget.
See [NVIDIA's GPU table](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html)
and [CUDA 13.0 driver requirements](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html).

| Environment variable | Meaning |
| --- | --- |
| `TUNING_SPEC_URL` | HTTPS URL or `s3://bucket/key` for one YAML tuning specification; required on first startup |
| `TUNING_WORK_DIR` | Writable work directory; default `/workspace/tuning` |
| `TUNING_CACHE_DIR` | Optional cache override; when absent, `/opt/token-cache` is discovered automatically if present; explicitly empty requests local preparation |
| `TUNING_ENV_FILE` | Optional private dotenv file for tuning settings; defaults to `/root/.config/decentralized-llm/tuning.env` when that file exists |
| `HF_TOKEN` | Optional Hugging Face token, supplied at runtime |
| `R2_ENDPOINT_URL` | HTTPS account endpoint for private R2 access, without a bucket suffix |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | R2 S3 credentials, supplied at runtime when using R2 |
| `AWS_SESSION_TOKEN` | Optional session token for temporary R2 credentials |
| `TUNING_RESULTS_URI` | Optional destination override; fresh S3 studies default to `runs/` beside their specification; required for HTTPS specs to upload results |
| `TUNING_UPLOAD_INTERVAL_SECONDS` | Seconds between periodic uploads; default `900` (15 minutes), must be positive |

### Environment variables in SSH sessions

Vast documents that container variables reach On-start, but are not inherited by
SSH/tmux/Jupyter sessions by default. Its published images handle this during their
own startup. See [Vast's Docker environment guide](https://docs.vast.ai/guides/instances/docker-environment#environment-variables).

This image restores its tuning settings automatically. Before starting SSH, and when
`start-tuning` runs as root, it saves an allowlist of tuning, R2, Hugging Face, and GPU
variables in `/run/decentralized-llm/environment.json`, with mode `600` in a private
directory. This file is outside the tuning work directory and is not uploaded in
result snapshots. The Bash profile restores these settings and puts `/opt/venv/bin`
first on `PATH`, so `python` finds the installed packages in SSH sessions. The three
project commands also restore missing settings independently of shell profiles.
There is no need to append credentials to `/etc/environment`.

Explicit variables in the invoking process take precedence, including explicit empty
values. Remaining values come from the private dotenv file, saved startup environment,
the container's initial process environment, then allowlisted assignments from an
existing `/etc/environment`, in that order. Host-side commands outside this image do
not read the container environment sources. Dotenv values are read as literals;
shell substitutions are never executed. A private dotenv file must belong to the
invoking user and have mode `600`. Never put it inside the image or tuning results.

Supply `R2_ENDPOINT_URL`, `TUNING_SPEC_URL`, `AWS_ACCESS_KEY_ID`, and
`AWS_SECRET_ACCESS_KEY` through Vast's environment settings. Use the exact account
endpoint below, without the bucket suffix. The image can preserve supplied values,
but a missing or mistyped key still needs correction. R2 failures now report safe
HTTP/error codes such as `401 Unauthorized` and `403 AccessDenied`, without printing
request messages or credentials.

### Automatic GPU and cache selection

Leave `CUDA_VISIBLE_DEVICES` unset to use all GPUs exposed to this container. No
fixed GPU index is required. An explicit mask is respected; an explicitly empty mask
disables CUDA visibility. The controller discovers device UUIDs and assigns a separate
mask to each trial, avoiding host-versus-container ordinal assumptions. Startup logs
show the selected CUDA pool, and `decentralized-llm tune status /workspace/tuning/study`
reports the pool and active trial assignments. Use these records and trial metrics to
check progress alongside GPU utilization.

The composed image discovers `/opt/token-cache` even if SSH loses the cache variable.
A fresh launch should log `verifying-cache` followed by `running`. Missing or invalid
selected caches fail verification instead of silently downloading a replacement.
Existing frozen inputs retain their previous cache choice; the update does not change
an experiment that already selected preparation. Use a fresh study for this image's
changed source provenance. Leave currently running studies on their original image.

The default [C4 dataset](https://huggingface.co/datasets/allenai/c4) and
[TinyLlama tokenizer](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T)
are public and ungated. Their pinned revisions were checked with anonymous HTTPS
requests. Preparation streams C4, saves uint16 token shards, and downloads only
tokenizer files, not TinyLlama model weights. No Hugging Face account or token is
required for this recipe. `HF_TOKEN` remains available for authenticated access or
future private/gated sources; do not bake it into the image or YAML.

## Use private Cloudflare R2 storage

Use `zesenwang/decentralized-llm:a100-cu130-20m-20tpp` in the Vast template.
Its verified registry digest is
`sha256:8d39a5011a40b555f5f20e4f8615fee2dd09af61d3eac1513487498f68c30ac7`.
This replaces the earlier `a100-cu130-c4-20tpp` and `a100-cu130-c4-20tpp-r2` tags.
Start a fresh study when changing the image: source and dependency changes invalidate
an existing study's software provenance checks. Existing R2 objects are retained;
saved upload destinations are not relocated.

To reuse the full prepared data image from the earlier build:

```bash
docker build --platform linux/amd64 -t decentralized-llm:a100-cu130 .
docker build --platform linux/amd64 -f docker/Dockerfile.tuning \
  --build-arg RUNTIME_IMAGE=decentralized-llm:a100-cu130 \
  --build-arg DATA_IMAGE=decentralized-llm-data:c4-train408076289-fullval-416190ac3687 \
  -t zesenwang/decentralized-llm:a100-cu130-20m-20tpp .
docker push zesenwang/decentralized-llm:a100-cu130-20m-20tpp
```

Create the credentials in Cloudflare; an AWS account is unnecessary:

1. Open **R2 Object Storage → Overview** in the Cloudflare dashboard.
2. Under **Account Details → API Tokens**, select **Manage**, then **Create Account API token**.
3. Choose **Object Read & Write** and scope access to the `decentralized-llm` bucket.
4. Create the token and save its **Access Key ID** and **Secret Access Key**. The secret
   is shown only once.

These are the S3 credentials used by the image; a general Cloudflare API bearer token
is not a substitute. See [R2 authentication](https://developers.cloudflare.com/r2/api/tokens/).
SDK authentication works independently of public bucket URLs and does not require
browser CORS rules; [Cloudflare's CORS documentation](https://developers.cloudflare.com/r2/buckets/cors/)
describes the browser-specific requirement.

Set these environment values on the Vast instance:

```text
R2_ENDPOINT_URL=https://24091f5293e8ee264b6d85ed771e3e60.r2.cloudflarestorage.com
TUNING_SPEC_URL=<the s3://.../spec.yaml URI printed by upload-spec>
TUNING_UPLOAD_INTERVAL_SECONDS=900
AWS_ACCESS_KEY_ID=<R2 Access Key ID>
AWS_SECRET_ACCESS_KEY=<R2 Secret Access Key>
```

Upload your YAML using the command below, then copy its `TUNING_SPEC_URL` output.
Omit `TUNING_RESULTS_URI` to use the automatic destination, or copy the matching value
printed by the command. Remove the old `TUNING_RESULTS_URI=s3://decentralized-llm/tuning`
setting: an explicit override still takes precedence. Remove any old interval of `300`
or replace it with `900`.

The SDK endpoint is the account URL **without `/decentralized-llm`**. The bucket name comes from each `s3://`
URI. The client uses R2's `auto` region, as in
[Cloudflare's boto3 example](https://developers.cloudflare.com/r2/examples/aws/boto3/).
Supply credentials through runtime environment variables, never through the YAML,
Dockerfile, committed files, or image build arguments. The launcher requires explicit
credential variables and does not search local AWS profiles or instance metadata.
Keep credential values out of shared or public Vast templates; supply them for the
individual instance.

For local commands, you can keep the endpoint and keys in a private file outside the
repository and tuning work directory:

```bash
mkdir -p ~/.config/decentralized-llm
touch ~/.config/decentralized-llm/r2.env
chmod 600 ~/.config/decentralized-llm/r2.env
```

Edit that file with your own values:

```bash
R2_ENDPOINT_URL='https://24091f5293e8ee264b6d85ed771e3e60.r2.cloudflarestorage.com'
AWS_ACCESS_KEY_ID='YOUR_R2_ACCESS_KEY_ID'
AWS_SECRET_ACCESS_KEY='YOUR_R2_SECRET_ACCESS_KEY'
```

Load the variables into your terminal before running the commands below:

```bash
set -a
. ~/.config/decentralized-llm/r2.env
set +a
```

Keep this file private and out of Git. For Vast, supply the same values through its
instance environment rather than copying the file into the image.

From this repository on your computer, export the endpoint and credential variables,
then upload the example specification:

```bash
uv run --locked tuning-r2 upload-spec \
  configs/tunings/20m-awc-8w-ring-a100.yaml \
  --prefix s3://decentralized-llm/tuning
```

Each upload creates a new folder named from the YAML filename, UTC timestamp, and
short unique ID. The command conditionally creates `spec.yaml`, verifies its length
and digest metadata, and prints the uploaded URI plus copyable `TUNING_SPEC_URL` and
`TUNING_RESULTS_URI` settings. A collision generates another folder name; existing
specifications are never overwritten. The old exact-object `--uri` option is rejected
with a migration hint.

```text
tuning/<spec-name>-<timestamp>-<id>/
  spec.yaml
  runs/<run-id>/
    latest.json
    snapshots/
    objects/
```

The image also
includes `tuning-r2`, so its installed command can be used directly without `uv`.
The AWS CLI is not required. Keep Vast's SSH launch mode and On-start
`start-tuning --background` unchanged. Fresh S3-based studies automatically upload
results beneath `runs/` in the specification's folder. An HTTPS specification can
also be combined with R2 uploads by setting `TUNING_RESULTS_URI` explicitly.
Configuration references continue to resolve against the image's
bundled `configs/tunings/`, regardless of the specification's R2 object key.

### Result snapshots and upload retries

Each fresh work directory receives its own run prefix beneath the experiment's
`runs/` directory, so multiple launches of the same specification retain separate
results. Its endpoint, bucket, and destination are saved in `r2.json`,
without credentials. Restarts reuse this destination; conflicting destination values
are rejected. Credentials may be rotated and the upload interval may be changed.
Removing `TUNING_RESULTS_URI` does not disable an already configured destination.
Existing studies without a saved upload destination do not infer a new location
from a changed specification URL; supply an explicit destination to enable uploads.
The uploader sends an immediate startup snapshot, waits 15 minutes between periodic
uploads by default, and sends a final snapshot when startup exits. The interval may
be overridden with a positive `TUNING_UPLOAD_INTERVAL_SECONDS` value.

Uploads include the frozen inputs, controller state, trial metrics and logs, reports,
heatmaps, and startup diagnostics. Dataset files, library/compiler caches,
checkpoints, temporary files, locks, and symlinks are excluded. Uploads stage one file
at a time rather than making a second copy of the entire study. Allow writable space
for the largest included file as well as the sweep's own outputs.

Snapshots refer to immutable objects named by their SHA-256 digest. Unchanged contents
can be reused across snapshots. A snapshot manifest records relative filenames, sizes,
and digests; `latest.json` points to a snapshot only after its uploads and remote
length/digest metadata checks succeed. Periodic captures are taken file by file while
training continues. They are progress backups, not a transaction across all controller
and log files or a portable training checkpoint. A final upload also runs after
completion, failure, or a handled interruption. Abrupt instance loss can prevent it;
the previous published snapshot remains available.
Snapshots and their content objects remain in R2 until removed. Increasing
`TUNING_UPLOAD_INTERVAL_SECONDS` reduces the number of historical log copies retained.

Tuning status and upload status are separate. Inspect both:

```bash
cat /workspace/tuning/startup.json
cat /workspace/tuning/uploads.json
cat /workspace/tuning/r2.json
```

If an upload fails, restore network access or credentials and retry without preparing
data or launching GPU trials:

```bash
start-tuning --upload-only
```

This uses the same startup lock, so it cannot run alongside an active worker in that
directory. Supply the same `TUNING_WORK_DIR` when using a nondefault path. A terminal
study's ordinary startup also retries its final upload without rerunning the study.
An upload failure leaves the local results intact; it does not reset trial retries or
change a completed study into a failed one. The foreground process reports exit code
`74` if tuning succeeded but its final upload failed. Check `uploads.json` when using
background startup, whose immediate exit only confirms that the worker was launched.

On a computer with this project's environment installed, set the endpoint and R2
credential variables, then retrieve the run URI shown in its upload status:

```bash
tuning-r2 download s3://decentralized-llm/tuning/EXPERIMENT/runs/RUN_ID --output ./vast-results
```

Use a new output directory. The command retrieves the latest published manifest,
recreates relative paths, and checks all file hashes before publishing the restored
directory. Reports are under `vast-results/study/`; frozen inputs are under
`vast-results/inputs/`. Restoring these artifacts is for inspection and retention;
it does not remove the controller's same-host/GPU and software requirements for
resuming training. The workflow leaves SSH available and does not stop or destroy
the Vast instance. Download or verify retained results before destroying it.

Live checks of the grouped layout passed on 2026-11-05: one specification received
two separate runs beneath its folder, with verified snapshot restoration and frozen
restart destinations. See the [grouped-layout validation record](performance/vast-r2-grouping-validation.json).
Earlier compiled GPU smoke, interruption, and upload-only checks remain recorded in
the [original R2 validation record](performance/vast-r2-validation.json).
Each rented instance still needs its own runtime credentials.

## Supply the tuning specification

Publish the raw contents of
[`configs/tunings/20m-awc-8w-ring-a100.yaml`](../configs/tunings/20m-awc-8w-ring-a100.yaml)
at an HTTPS URL or R2 object key, or use that file as a starting point. The example runs a full 20M,
20-token-per-parameter campaign at context length 128 and a global batch of 128
sequences. Each trial packs eight logical AWC ring workers onto one physical GPU.
It searches learning rate, weight decay, and AdamW betas, then confirms finalists.
It permits two concurrent trials, limited automatically by available GPUs, and does
not assume that GPU indices 0 and 1 both exist.

References in `base.configs` resolve as if the downloaded YAML lived in the image's
`configs/tunings/` directory. For example:

```yaml
base:
  configs:
    - ../base.yaml
    - ../models/20m.yaml
    - ../local-packed-8-20tpp.yaml
  overrides:
    training.checkpoint_policy: none
    runtime.execution_backend: a100
    runtime.compile: true
```

Those files come from the image, not from URLs beside the specification. References
must remain inside the bundled configurations. Use `base.overrides` to customize
settings, or rebuild the image to add a shared configuration file. The launcher
disables local defaults and selects local CUDA execution. Compiler caches and outputs
live under `TUNING_WORK_DIR`; data is prepared there when neither an explicit cache
nor the bundled `/opt/token-cache` is selected. It preserves model dimensions, batching, logical workers,
execution backend, and search parameters.

This workflow requires `training.checkpoint_policy: none`, including phase search
values. It reports an incompatible specification rather than silently disabling
requested checkpoints. Dataset preparation retains the requested training budget and
validation split; the full example uses complete C4 validation.

The first startup saves both the downloaded YAML and the resolved inputs before
preparation. Preparation and tuning use the same frozen configuration. Later starts
reuse those inputs, even if the URL's contents change. Use a fresh work directory for
a new experiment. `inputs/spec.yaml` marks a successfully frozen experiment. Until
that file exists, a restart downloads the URL again, allowing you to correct invalid
YAML or references; the rejected download remains in `inputs/original.yaml` for
diagnosis. After freezing, even a preparation failure reuses the saved inputs.
Downloads have bounded retries and timeouts; failures remain visible over SSH.

## Monitor and restart

The foreground `start-tuning` command is useful with ordinary Docker. Vast uses
`start-tuning --background` to keep SSH independent of sweep completion. A lock
prevents duplicate startup workers for the same directory.

For a local run, reserve idle GPUs and keep the working directory in a bind mount:

```bash
mkdir -p runs/vast-local
docker run --rm --gpus all --hostname tuning-local --shm-size=1g \
  -e TUNING_SPEC_URL='https://YOUR_HOST/tuning.yaml' \
  -v "$PWD/runs/vast-local:/workspace/tuning" \
  decentralized-llm:a100-cu130
```

Use the same hostname and GPU pool when recreating that local container to resume.
The `--shm-size` flag above is for local Docker; let Vast configure its own shared
memory. Run only one independent sweep per physical GPU pool.

The default directory layout is:

| Path under `/workspace/tuning` | Contents |
| --- | --- |
| `startup.log`, `startup.json` | Startup/preparation/controller log and startup status |
| `inputs/original.yaml` | Downloaded specification |
| `inputs/base.yaml`, `inputs/spec.yaml` | Frozen resolved inputs |
| `inputs/cache.json` | Frozen cache selection |
| `r2.json`, `uploads.json` | Frozen R2 destination and separate upload status, when enabled |
| `data/c4/` | Prepared token cache when no external cache was selected |
| `cache/` | Hugging Face and compilation caches |
| `study/` | Controller state, trials, metrics, and reports |

Composed images keep their prepared cache at `/opt/token-cache`, outside this work
directory. It is read directly from the image and is not copied into `data/c4/`.

After connecting through Vast's SSH command:

```bash
tail -n 100 /workspace/tuning/startup.log
cat /workspace/tuning/startup.json
decentralized-llm tune status /workspace/tuning/study
decentralized-llm tune report /workspace/tuning/study
nvidia-smi
```

The study commands become available after preparation creates the study. If using a
custom `TUNING_WORK_DIR`, substitute its absolute path in these commands. The updated
image restores tuning settings in SSH sessions; older images require explicit exports.
Use `tail -f` for live logs. Download results to your computer using the
SSH host and port shown by Vast:

```bash
scp -P PORT -r root@HOST:/workspace/tuning/study ./vast-study
scp -P PORT -r root@HOST:/workspace/tuning/inputs ./vast-inputs
```

On restart, a valid existing token cache is reused. A running or interrupted study
resumes from its saved controller state without downloading a replacement YAML.
A completed or failed study is left available for inspection; startup does not reset
retry counts or repeatedly relaunch a failed campaign.

Controller interruption preserves submitted trial records for reconciliation.
Stopping only the controller can leave its detached trial processes running; do not
start another study on the same GPU pool while they remain active. Stopping the whole
container also stops its trials. With checkpoints disabled, interrupted trial
training cannot continue from its last optimizer step; the controller reconciles the
attempt and applies its existing retry policy. Unresolved attempts are not
automatically discarded.

Local resume requires the same saved hostname, visible GPU UUIDs, cache, and software
provenance. Frozen configurations contain absolute work-directory paths, so keep that
path unchanged. Moving a work directory to another host is not transparent study resume.
Keep results before destroying an instance; Vast container storage survives a stop
but is deleted with the instance. See [Vast storage behavior](https://docs.vast.ai/guides/instances/storage/types).

## Disk budget and validation

The target is **10,000,000,000 bytes of total disk**, not a 10 GB image plus unlimited
runtime storage. Vast currently documents a 10 GB minimum allocation, fixed at
instance creation. Its published storage accounting does not establish whether every
image layer counts against the renter's quota, so budget conservatively for the image
plus writable files and check actual usage on the rented instance.

### Current image with automatic SSH environment and cache recovery

The startup update published on **2026-11-05** has these unpacked sizes:

| Image | Bytes |
| --- | ---: |
| Runtime: `decentralized-llm:a100-cu130` | 6,342,457,339 |
| Composed: `zesenwang/decentralized-llm:a100-cu130-20m-20tpp` | 7,557,055,983 |

Real SSH connections verified the installed Python interpreter, restored tuning/R2
settings, private environment-file permissions, separate host keys, and restart
identity. A process launched with an empty environment recovered its tuning settings.
The full bundled cache passed offline checks with `TUNING_CACHE_DIR` absent, without
creating a second data copy. GPU discovery with `CUDA_VISIBLE_DEVICES` absent selected
the sole exposed GPU by UUID, even though its physical host index was 1.

A live R2 specification launched automatically through `start-tuning --background`
with a deliberately cleared environment. One compiled 20M synchronous packed trial
completed five updates at context 512 and global batch 64 on a local RTX 5000 Ada.
The smoke test used 163,840 training tokens and 16,384 validation tokens from a separate
bounded cache; it does not establish a full 20-TPP campaign or A100 performance result.
Immediate, periodic, and final uploads succeeded. The final writable layer was
67,819,104 bytes; active peak usage was not measured. The full CPU suite passed
**1,234 tests** with 81 CUDA tests deselected, plus Ruff, formatting, Pyright, and
Dockerfile checks.

The [startup validation record](performance/vast-startup-validation.json) contains the
new digest, image checks, and live R2 run. Locked dependencies and the full dataset
remain unchanged. The existing running Vast study can keep its original image;
this update changes source provenance and is intended for fresh studies. Remote
verification of the updated image on Vast/A100 remains separate from these local checks.

### Historical image with SSH host-key fix

The SSH correction published on **2026-11-05** has these unpacked sizes:

| Image | Bytes |
| --- | ---: |
| Runtime: `decentralized-llm:a100-cu130` | 6,342,446,789 |
| Composed: `zesenwang/decentralized-llm:a100-cu130-20m-20tpp` | 7,557,045,433 |

Instance `59280334` pulled the preceding digest but could not accept SSH because
`sshd` reported `no hostkeys available`. The base image intentionally removes
build-time private host keys. Vast's SSH setup found OpenSSH already installed and
did not regenerate them. The corrected image wraps `/usr/sbin/sshd` to run
`ssh-keygen -A` before executing the original daemon, including when Vast overrides
the entrypoint. A Debian package diversion preserves the wrapper across OpenSSH
reinstallation. Existing host keys are retained on restart.

Two local containers passed real SSH authentication using the direct `sshd`
entrypoint, without running On-start first. Their host keys differed, and a restarted
container retained its keys and accepted a new connection. No host keys are bundled;
generated private keys have mode `600`. OpenSSH reinstallation, 74 startup tests,
Ruff, Pyright, Dockerfile checks, imports, command availability, and offline full-cache
verification also passed. Reproduce the SSH integration check without GPUs:

```bash
uv run --locked python scripts/check_container_ssh.py \
  zesenwang/decentralized-llm:a100-cu130-20m-20tpp
```

The [SSH validation record](performance/vast-ssh-validation.json) records the corrected
image and checks. The full token cache and locked dependencies are unchanged. The
image still leaves about **2.44 GB** before writable files against the 10 GB target.
Vast's additional SSH installation layer also consumes disk space; the supplied logs
show it installing extra packages. Actual Vast disk usage and an end-to-end connection
to a replacement Vast instance remain unverified.

### Historical grouped-experiment image, before SSH correction

The image published on **2026-11-05** has these unpacked sizes:

| Image | Bytes |
| --- | ---: |
| Runtime: `decentralized-llm:a100-cu130` | 6,341,178,826 |
| Composed: `zesenwang/decentralized-llm:a100-cu130-20m-20tpp` | 7,555,777,470 |

The composed image is **7.56 GB**, leaving **2.44 GB** of the 10 GB target before
runtime files. Dependency versions and the full cache are unchanged. The update
passed 229 relevant tests, including 139 focused R2/startup tests, plus Ruff,
Pyright, Dockerfile checks, container imports, C/C++ compiler checks, and offline
full-cache verification with no second data copy. A live R2 test verified the new
folder layout and restored snapshots from two separate runs; its contents were
explicit storage-validation fixtures, without GPU training.

The source, image digest, live checks, and cleanup inventory for that build are recorded in
the [grouped-layout validation record](performance/vast-r2-grouping-validation.json).
Historical records below retain their original image IDs and measurements. No new
full-campaign peak measurement or remote A100 run was performed for this update.

### Earlier R2 image measurements

The R2 image built on **2026-11-05** has these unpacked sizes:

| Image | Bytes |
| --- | ---: |
| Runtime: `decentralized-llm:a100-cu130-r2` | 6,341,176,294 |
| Composed: `zesenwang/decentralized-llm:a100-cu130-c4-20tpp-r2` | 7,555,774,938 |

The composed image is **7.56 GB**, leaving **2.44 GB** against the target before
runtime files. Existing dependency versions are unchanged; the R2 SDK adds about
22 MB. The full 20M cache, including complete validation, passed an offline check
with a read-only image and no second data copy.

The checks passed 1,175 CPU tests, including 125 focused R2/startup tests, plus Ruff,
Pyright, Dockerfile checks, imports, and C/C++ compilation with Python headers.
A local RTX 5000 Ada ran one compiled 20M packed trial with eight logical workers,
five steps, and a separate bounded smoke cache. Private R2 spec fetching, periodic
and final uploads, SHA-256 verified restoration of 30 files, SIGTERM interruption,
and an upload-only retry without GPUs passed against the actual bucket. The published
image retains its full cache; the bounded cache was a test-only bind mount.

The completed smoke had **14,014,007 bytes** of writable files at exit. An earlier
run, interrupted after entering full validation, had a sampled writable peak of
**13,868,243 bytes** during compilation, validation, and upload. Sampling missed the
completed smoke's active phase and can miss temporary one-file upload copies. These
figures do not establish full-campaign peak usage or Vast's quota accounting.
Remote A100 execution remains unverified. Exact identities and limits are in the
[R2 validation record](performance/vast-r2-validation.json).

### Earlier reusable data-image measurements

The runtime and composed images built on **2026-11-05** have these unpacked sizes:

| Image | Bytes |
| --- | ---: |
| Runtime: `decentralized-llm:a100-cu130` | 6,318,994,639 |
| Data: `decentralized-llm-data:c4-train408076289-fullval-416190ac3687` | 1,214,598,644 |
| Composed: `decentralized-llm:a100-cu130-c4-20tpp` | 7,533,593,283 |

The composed image is **7.53 GB**, leaving **2.47 GB** against the target before
runtime caches and outputs. The [data-image validation record](performance/vast-data-image-validation.json)
records the image identities and checks. Full-cache verification passed locally with
network access disabled and a read-only container filesystem, using writable tmpfs
mounts for work and temporary files. It neither copied the data into the work
directory nor imported the Hugging Face preparation libraries. A data-image build
containing a corrupted shard was rejected with a checksum error.

The focused CPU checks passed 147 tests, including 57 startup tests; lint, type
checking, and both Dockerfile checks also passed. These checks validate packaging
and offline cache reuse. They do not establish GPU execution or full-campaign peak
disk use for the newly composed image, and Vast's actual quota remains untested.

### Earlier automatic-preparation smoke test

Before reusable data-image support, validation on **2026-11-05** produced the
following measurements for the earlier `decentralized-llm:a100-cu130` build. The
[original validation record](performance/vast-container-validation.json) identifies
that image by its immutable ID. These historical measurements are separate from the
current image sizes above. Sizes below are decimal bytes.

| Measurement | Bytes |
| --- | ---: |
| Unpacked image | 6,318,991,884 |
| Complete 20M cache, including tokenizer and metadata | 1,214,598,644 |
| Maximum sampled writable layer during bounded preparation and sweep | 21,155,962 |
| Image + writable layer after adding the complete cache | 7,554,746,490 |
| Remaining against the 10 GB target | 2,445,253,510 |

The startup test fetched its specification over HTTPS without credentials, prepared
a fresh bounded C4 cache containing 524,289 training and 16,385 validation tokens,
and completed two compiled 20M packed trials with eight logical workers on an
RTX 5000 Ada. Its writable layer was sampled 35 times at five-second intervals;
the sampled maximum is not a continuous peak measurement. Other jobs were active,
so these runs do not establish performance. Restarting the completed study returned
success with unchanged state and no additional trials. Image checks and the CPU
test suite also passed.

The complete cache was checksum-verified inside the image and then copied into the
smoke container for the aggregate Docker size measurement. That total includes the
complete cache, bounded smoke data, results, and compilation artifacts. Its token
arrays account for 1,210,975,170 bytes. **Full-cache preparation peak usage, the full
campaign, A100 execution, and Vast's actual disk quota were not tested.** These
measurements show 2.45 GB of headroom for the tested contents; they do not prove that
every stage of the complete campaign fits. A packed checkpoint can approach 1.9 GiB,
which is why this workflow requires checkpoint-free tuning.

Measure the unpacked image rather than its compressed registry download:

```bash
docker image inspect decentralized-llm:a100-cu130 --format '{{.Size}}'
docker image inspect zesenwang/decentralized-llm:a100-cu130-20m-20tpp --format '{{.Size}}'
```

During preparation, compilation, and the sweep, monitor `df -h` and
`du -sh /workspace/tuning`. Package-download caches are excluded from the image, while
compiler artifacts are retained under the work directory for reuse between trials.
Do not delete token caches or active compiler files to make a live sweep fit.

Local Ada validation exercises the 20M experimental A100 kernel path but does not
replace a run on an A100. The full campaign (up to 66 new executions before retries),
other models, and other batch shapes require their own resource measurements. Do not
reduce the training budget or validation split silently to meet the disk target.
