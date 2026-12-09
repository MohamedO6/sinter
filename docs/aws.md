# An AWS GPU machine

How to run sinter on an EC2 GPU instance, and how to check that a campaign there works and times well. It uses two instances, cheapest first:

| Step | Instance | GPUs | vCPUs, memory | Quota to raise |
| --- | --- | --- | --- | --- |
| 1 | `g6e.xlarge` | 1 L40S, 48 GB | 4, 32 GiB | Running On-Demand G and VT instances: 4 vCPUs or more |
| 1b, only for `--two-arms` | `p5.4xlarge` | 1 H100, 80 GB | 16, 256 GiB | Running On-Demand P instances: 16 vCPUs or more |
| 2 | `p6-b200.48xlarge` | 8 B200 | 192, 2 TiB | Running On-Demand P instances: 192 vCPUs or more |

Ask for the quotas in Service Quotas (EC2) in the region you will use; an answer can take a day. `aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=p6-b200.48xlarge` lists the zones that have the B200 instance. Where it has no on-demand capacity, an EC2 Capacity Block for ML reserves it for a set time instead.

On an L40S, tests, calibration, `submit` and the final measurement run in the default one-arm mode, which loads one copy of FLUX 3 Image Klein at a time. Two arms (`--two-arms`) do not fit in the 48 GB of one L40S, even with `--release-memory`: a test or a calibration there runs out of GPU memory in the VAE decode of a 1024x1024 case. Use `--two-arms` only on a GPU of 80 GB or more, such as the H100 of a `p5.4xlarge`, where two arms load FLUX 3 Image Klein next to each other.

## Launch

The AMI is the AWS Deep Learning Base OSS Nvidia Driver GPU AMI on Ubuntu 22.04: it has the NVIDIA driver, and Ubuntu 22.04 lets an unprivileged user have a network of its own (Ubuntu 23.10 and later need `sysctl kernel.apparmor_restrict_unprivileged_userns=0` for that). The target's packages are CUDA 13 wheels, which need driver 580 or newer.

```
REGION=us-east-1
AMI=$(aws ssm get-parameter --region $REGION --query Parameter.Value --output text \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id)
aws ec2 run-instances --region $REGION --image-id $AMI --instance-type g6e.xlarge \
  --key-name <your key pair> --security-group-ids <a group that allows SSH from your address> \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":500,"VolumeType":"gp3"}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=sinter}]'
```

For step 2, use `--instance-type p6-b200.48xlarge`. Its NVMe disks are mounted at `/opt/dlami/nvme` by the AMI; put the machine's folder there with `HARNESS_DATA=/opt/dlami/nvme/sinter` in `.env`. They are erased when the instance stops.

End each step with `aws ec2 terminate-instances --region $REGION --instance-ids <id>`: the instance is paid until then.

## Set up

```
ssh ubuntu@<address>
nvidia-smi                                                 # the GPUs, and driver 580 or newer
sudo apt-get update && sudo apt-get install -y bubblewrap socat   # Claude Code's sandbox
curl -LsSf https://astral.sh/uv/install.sh | sh && . ~/.local/bin/env
git clone https://github.com/lucasliao0403/sinter && cd sinter && uv sync
chmod o+x ~                                                # the user of the code under test runs .venv's Python
curl -fsSL https://claude.ai/install.sh | bash && claude   # log in once, then /exit
echo "HF_TOKEN=<token>" >> .env && chmod 600 .env          # the FLUX weights are gated
tmux new -s sinter
sudo .venv/bin/sinter setup --target flux3_klein
sudo .venv/bin/python -m targets.flux3_klein.make_cases
sudo .venv/bin/sinter originals --target flux3_klein
```

Ubuntu makes a home folder that other users cannot enter (mode 750). The fake target of `sinter smoke` runs as user 65532 in the harness's own Python, in `.venv`, so `chmod o+x ~` lets every user through the home folder; `sinter setup` warns when they cannot. It lets them read only the files that every user may read, so `.env`, which holds keys, is for its owner only.

`claude` prints a link to log in with when the machine has no browser. In place of the login, `claude setup-token` makes a token for `CLAUDE_CODE_OAUTH_TOKEN` in `.env`.

The store is `/var/tmp/sinter/store`. To use a store on S3 instead, such as one that has the hidden cases and the B200 originals already, put `HARNESS_STORE=s3://<bucket>/<prefix>` and the AWS keys in `.env`, and skip `make_cases`.

## Check step 1: one L40S

1. No command prints a `WARNING` about isolation.
2. `sinter setup` ends with the GPU Python and the weights, and prints no `WARNING: not done`: Nsight Compute comes from NVIDIA's repository for this Ubuntu (`ubuntu2204` in the keyring's URL), and `ncu --version` and `ls /opt/cutlass/include` work.
3. `sinter originals` says `from NVIDIA L40S`, and its originals are under `originals/flux3_klein/L40S/`. `sudo jq .host /var/tmp/sinter/store/originals-runs/flux3_klein/*/result.json` shows the driver (595), the CUDA version, the L40S with its memory and power limit, and the CPU model.
4. `limits.json` has no L40S limits. `sudo .venv/bin/sinter calibrate --target flux3_klein --write` makes them; do not commit them.
5. While `sudo .venv/bin/sinter submit --target flux3_klein --candidate targets/flux3_klein/code` runs, in a second window: `ps -o user,pid,cmd -C python` shows each arm as user 65532, and `sudo readlink /proc/<arm pid>/ns/net` differs from `readlink /proc/self/ns/net`. The verdict is `rejected`: the starting code is not faster than itself.
6. `sudo .venv/bin/sinter smoke` prints PASS. It runs the real agent on the fake target as your user, and spends up to $8 of Claude budget.
7. `sudo .venv/bin/sinter campaign --target flux3_klein --agent-dollars 20 --hours 2 --max-failures-in-a-row 5` runs its first sessions; `sinter status` and `sinter report --campaign <id>` show tests with verdicts, and the agent's files belong to `ubuntu`.

## Check step 2: eight B200s

A run here sees `B200:8`. Originals and limits are kept per GPU type, so it uses the `B200` limits of `limits.json`, and the B200 originals when `HARNESS_STORE` names the S3 store that holds them. With a store of its own, `sinter originals` makes them first.

1. `nvidia-smi` lists 8 B200s, and `sinter originals` says `B200:8`.
2. A `sinter submit` of the starting code against itself uses the `B200` limits and originals.
3. Steps 1, 5 and 7 of the L40S check.

## Timing check: best against best

The agent works on the same CPUs as the tests. Measure what that costs in timing noise by testing the starting code against itself, once on a quiet machine and once while the agent works:

1. Quiet: with nothing else running, run `sudo .venv/bin/sinter submit --target flux3_klein --candidate targets/flux3_klein/code` three times. Note for each the gain and its uncertainty (`improvement`, `uncertainty` in the printed decision) and the table of the kinds.
2. Busy: start a campaign as in step 7, wait until a session works, and run the same three submits in a second window. Each waits until no test of the campaign holds the GPUs, then runs while the agent edits, compiles and reads.
3. Optional worst case: the same three submits next to `stress-ng --cpu $(nproc) --timeout 60m` (`sudo apt-get install -y stress-ng`).

What to look for: every verdict is `rejected`, and each gain is within about twice its uncertainty of 0. The busy uncertainty is no more than about 1.5 times the quiet one, and no kind moves by more than its noise explains. If the busy runs are much noisier, the agent's work spoils the tests' timing on that machine.

## Warm session check: one L40S

How fast a warm script gives its first answer on FLUX 3 Image Klein (issue 123), against a cold script, and what `cuda-checkpoint` and CRIU add. It needs the owner's approval, as every paid run does.

Use a `g6e.2xlarge` (one L40S, 64 GiB): `cuda-checkpoint` moves the session's GPU memory to host memory, which 32 GiB may not hold. Launch and set up as above, with `sinter setup`, `make_cases` and `sinter originals`; no campaign or calibration is needed.

1. The block to time: `sudo .venv/bin/python -m harness.measure_warm --target flux3_klein --list` prints the torch modules of the adapter by name. Pick the first block of the single-stream DiT blocks, for example `pipeline.dits.distilled.single_blocks.0`.
2. Without the snapshot tools: `sudo .venv/bin/python -m harness.measure_warm --target flux3_klein --block <block> --trials 5 | tee ~/warm-plain.txt`. A set-aside ends the session here, and the trial after it and after the crash loads anew.
3. Install the snapshot tools. `cuda-checkpoint` is a binary in NVIDIA's repository: `sudo curl -fsSL -o /usr/local/bin/cuda-checkpoint https://raw.githubusercontent.com/NVIDIA/cuda-checkpoint/main/bin/x86_64_Linux/cuda-checkpoint && sudo chmod +x /usr/local/bin/cuda-checkpoint`. CRIU needs version 4 or newer with its CUDA plugin; Ubuntu 22.04 has an older one, so use its PPA: `sudo add-apt-repository -y ppa:criu/ppa && sudo apt-get install -y criu`. Note `criu --version`, `sudo criu check`, and where the package put the CUDA plugin (`dpkg -L criu | grep -i cuda`).
4. With the tools: the same command, into `~/warm-snapshot.txt`. In a second window, `free -g` while the trials after the set-aside run, and `sudo du -sh /tmp/sinter-warm-*/snapshot` after the first trial.
5. Terminate the instance.

Each run prints one JSON line per trial, the seconds of each `cuda-checkpoint` and CRIU call, and the median of each kind of trial. Put both outputs in issue 123; they are run outputs and stay out of git.

What to look for:

- `block` and `step`: the median `wall` after the first trial is the first-answer time of a warm script; the goal is about 10 s. `load` is the share of the model build, `first` and `seconds` the first and the later run of the block or step. The `error` of each is 0 or close to it: the code is the starting code.
- `cold step`: the same trial with a load of the model, for comparison. Its `load` against that of a warm `step` is what the session saves.
- `aside` and `after aside`: with `cuda-checkpoint`, `after aside` is near a warm `step`, and `snapshot_seconds` shows `suspend` and `resume`. Without it, `after aside` is near the first trial.
- `crash` and `after crash`: with CRIU, `after crash` says `"restored": true` and is faster than a cold start; `dump` is paid once, after the first trial of a session. A failed `criu dump` or `restore` falls back to a cold start: its log is `dump.log` or `restore.log` in the snapshot folder.
- A trial with `stderr` in its line failed: the line holds the end of its error.
