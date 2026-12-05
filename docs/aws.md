# An AWS GPU machine

How to run sinter on an EC2 GPU instance, and how to check that a campaign there works and times well. It uses two instances, cheapest first:

| Step | Instance | GPUs | vCPUs, memory | Quota to raise |
| --- | --- | --- | --- | --- |
| 1 | `g6e.xlarge` | 1 L40S, 48 GB | 4, 32 GiB | Running On-Demand G and VT instances: 4 vCPUs or more |
| 2 | `p6-b200.48xlarge` | 8 B200 | 192, 2 TiB | Running On-Demand P instances: 192 vCPUs or more |

Ask for the quotas in Service Quotas (EC2) in the region you will use; an answer can take a day. `aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=p6-b200.48xlarge` lists the zones that have the B200 instance. Where it has no on-demand capacity, an EC2 Capacity Block for ML reserves it for a set time instead.

On a `g6e.xlarge`, two arms of a test load FLUX 3 Image Klein next to each other in 32 GiB of memory and on 4 cores. If a load runs out of memory, use a `g6e.2xlarge` (one L40S, 8 vCPUs, 64 GiB).

## Launch

The AMI is the AWS Deep Learning Base OSS Nvidia Driver GPU AMI on Ubuntu 22.04: it has the NVIDIA driver, and Ubuntu 22.04 lets the user `nobody` have a network of its own (Ubuntu 23.10 and later need `sysctl kernel.apparmor_restrict_unprivileged_userns=0` for that). The target's packages are CUDA 13 wheels, which need driver 580 or newer.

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
curl -LsSf https://astral.sh/uv/install.sh | sh && . ~/.local/bin/env
git clone https://github.com/lucasliao0403/sinter && cd sinter && uv sync
curl -fsSL https://claude.ai/install.sh | bash && claude   # log in once, then /exit
echo "HF_TOKEN=<token>" >> .env                            # the FLUX weights are gated
tmux new -s sinter
sudo .venv/bin/sinter setup --target flux3_klein
sudo .venv/bin/python -m targets.flux3_klein.make_cases
sudo .venv/bin/sinter originals --target flux3_klein
```

`claude` prints a link to log in with when the machine has no browser. In place of the login, `claude setup-token` makes a token for `CLAUDE_CODE_OAUTH_TOKEN` in `.env`.

The store is `/var/tmp/sinter/store`. To use a store on S3 instead, such as one that has the hidden cases and the B200 originals already, put `HARNESS_STORE=s3://<bucket>/<prefix>` and the AWS keys in `.env`, and skip `make_cases`.

## Check step 1: one L40S

1. No command prints a `WARNING` about isolation.
2. `sinter setup` ends with the GPU Python and the weights. Its warnings name the commands of the kernel tools that failed on Ubuntu (Nsight Compute and CUTLASS come from Debian commands in `runtime.json`): note which.
3. `sinter originals` says `from NVIDIA L40S`, and its originals are under `originals/flux3_klein/L40S/`.
4. `limits.json` has no L40S limits. `sudo .venv/bin/sinter calibrate --target flux3_klein --write` makes them; do not commit them.
5. While `sudo .venv/bin/sinter submit --target flux3_klein --candidate targets/flux3_klein/code` runs, in a second window: `ps -o user,pid,cmd -C python` shows the arms as `nobody`, and `sudo readlink /proc/<arm pid>/ns/net` differs from `readlink /proc/self/ns/net`. The verdict is `rejected`: the starting code is not faster than itself.
6. `sudo .venv/bin/sinter smoke` prints PASS. It runs the real agent on the fake target as your user, and spends up to $8 of Claude budget.
7. `sudo .venv/bin/sinter campaign --target flux3_klein --agent-dollars 20 --hours 2 --max-failures-in-a-row 5` runs its first sessions; `sinter status` and `sinter report --campaign <id>` show tests with verdicts, and the agent's files belong to `ubuntu`.

## Check step 2: eight B200s

The GPU name of a run is the type and the count of the GPUs it sees: here `B200:8`, whose originals and limits are its own. With `CUDA_VISIBLE_DEVICES=0` a run sees one GPU, `B200`, and uses the B200 limits that `limits.json` has.

1. `nvidia-smi` lists 8 B200s, and `sinter originals` says `B200:8`.
2. For the limits of `B200:8`, run `sinter calibrate --write`, or, for this check only, copy the `B200` entry of `limits.json` to a `B200:8` key: a test runs the model on the first GPU, so its outputs are those of one B200.
3. Steps 1, 5 and 7 of the L40S check.

## Timing check: best against best

The agent works on the same CPUs as the tests. Measure what that costs in timing noise by testing the starting code against itself, once on a quiet machine and once while the agent works:

1. Quiet: with nothing else running, run `sudo .venv/bin/sinter submit --target flux3_klein --candidate targets/flux3_klein/code` three times. Note for each the gain and its uncertainty (`improvement`, `uncertainty` in the printed decision) and the table of the kinds.
2. Busy: start a campaign as in step 7, wait until a session works, and run the same three submits in a second window. Each waits until no test of the campaign holds the GPUs, then runs while the agent edits, compiles and reads.
3. Optional worst case: the same three submits next to `stress-ng --cpu $(nproc) --timeout 60m` (`sudo apt-get install -y stress-ng`).

What to look for: every verdict is `rejected`, and each gain is within about twice its uncertainty of 0. The busy uncertainty is no more than about 1.5 times the quiet one, and no kind moves by more than its noise explains. If the busy runs are much noisier, the agent's work spoils the tests' timing on that machine.
