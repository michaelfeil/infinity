# Deploy Infinity on Runcrate

Deploy [Infinity](https://github.com/michaelfeil/infinity) on an on-demand GPU instance on [Runcrate](https://www.runcrate.ai/), an AI cloud with per-second billing and zero egress fees.

## 1. Install the Runcrate CLI

Install the [Runcrate CLI](https://www.runcrate.ai/docs/cli/installation) and sign in:

```bash
curl -sSL https://runcrate.ai/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
runcrate login
```

On a headless machine, export `RUNCRATE_API_KEY` from **Dashboard > API Keys** instead of running `runcrate login`.

## 2. Launch a GPU instance

Check available GPUs and live hourly rates (an `L40S`, `RTX5090`, or `RTXPro6000` works well for high-throughput embedding and reranking workloads):

```bash
runcrate instances types --gpu L40S
```

Create an instance with the `ubuntu-train` template (includes Docker and the NVIDIA container runtime). Setting `--max-runtime` and `--idle-stop` automatically terminates forgotten instances so they stop billing:

```bash
runcrate instances create --name infinity \
  --gpu L40S \
  --template ubuntu-train \
  --max-runtime 8h \
  --idle-stop 30m
```

Wait until the instance reports `running`:

```bash
runcrate instances status infinity
```

You can also pre-fill the launch form in the browser with a 1-click deploy link for [1x L40S](https://www.runcrate.ai/deploy?gpu=l40s&count=1&image=ubuntu-train&src=infinity) or [1x RTX 5090](https://www.runcrate.ai/deploy?gpu=rtx-5090&count=1&image=ubuntu-train&src=infinity).

## 3. Start the Infinity container

Run `michaelf34/infinity:latest` over keyless SSH (`runcrate ssh`):

```bash
# Single embedding model
runcrate ssh infinity -- "docker run -d --name infinity --gpus all \
  -p 7997:7997 \
  -v /root/infinity-cache:/app/.cache \
  michaelf34/infinity:latest v2 \
  --model-id michaelfeil/bge-small-en-v1.5 \
  --port 7997 \
  --api-key my_secret_key"
```

To serve multiple embedding and reranking models on the same GPU, pass `--model-id` multiple times:

```bash
runcrate ssh infinity -- "docker run -d --name infinity --gpus all \
  -p 7997:7997 \
  -v /root/infinity-cache:/app/.cache \
  michaelf34/infinity:latest v2 \
  --model-id michaelfeil/bge-small-en-v1.5 \
  --model-id mixedbread-ai/mxbai-rerank-xsmall-v1 \
  --port 7997 \
  --api-key my_secret_key"
```

Check container logs until the server is ready:

```bash
runcrate ssh infinity -- docker logs -f infinity
```

## 4. Expose port 7997 and call the API

Get the instance IP with `runcrate instances info infinity`, or create a managed HTTPS link to port `7997` from the Runcrate dashboard (or with the `runcrate_instance_link` resource in the [Runcrate Terraform provider](https://registry.terraform.io/providers/runcrateai/runcrate)).

Query the OpenAI-compatible embeddings endpoint:

```python
from openai import OpenAI

# Use the full managed HTTPS link unchanged, or http://<instance-ip>:7997 for direct access.
client = OpenAI(
    api_key="my_secret_key",
    base_url="https://<your-runcrate-https-link>",
)

response = client.embeddings.create(
    model="michaelfeil/bge-small-en-v1.5",
    input="What is Deep Learning?",
)
print(len(response.data[0].embedding))
```

## 5. Clean up

Terminate the instance when finished to stop billing:

```bash
runcrate instances delete infinity
```
