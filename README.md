# Abiotic Mind

Abiotic Mind is an open-source workspace for fine-tuning language models on your own GPU or managed cloud GPUs. It lets you find models on Hugging Face, upload and validate training data, configure LoRA or QLoRA training, monitor jobs, and download the resulting adapters from one clean interface.

[Open the interface preview](https://abiotic-mind.boz-legacy-l-5079.chatgpt.site)

## What you can do

- Fine-tune Hugging Face models with SFT, pre-training, DPO, KTO, or ORPO.
- Use LoRA, QLoRA, frozen-layer, or full fine-tuning.
- Train with a local GPU runner or cloud GPUs when enabled by your deployment.
- Upload JSON or JSONL datasets and validate them before training.
- Monitor progress, loss, logs, runtime, and estimated cloud cost.
- Download trained adapter artifacts when a job finishes.
- Connect LM Studio for local model evaluation.
- Sign in with email and password or Google when Google sign-in is enabled.

## Run Abiotic Mind locally

You need Git, Node.js 22 or newer, and Python 3.11 or newer. An NVIDIA CUDA GPU is recommended for training.

Clone the project and install the training engine:

```bash
git clone https://github.com/Jnavas0/Abiotic-Mind.git
cd Abiotic-Mind
./scripts/setup-engine.sh
```

Start the API:

```bash
./scripts/start-api.sh
```

In a second terminal, start the web app:

```bash
cd Abiotic-Mind
npm ci
npm run dev
```

Open the URL printed by the web app and create your account.

On Windows PowerShell, use `scripts/setup-engine.ps1` and `scripts/start-api.ps1` instead of the Bash scripts.

## Train a model

1. Create an account or sign in.
2. Open **Models** and choose a public model from Hugging Face.
3. For a private or gated model, open **Settings** and add a Hugging Face read token.
4. Open **Datasets** and upload a JSON or JSONL training file.
5. Open **Runners** and connect a local GPU, or select cloud compute if it is available.
6. Open **Training**, select your model and dataset, then choose a training method. LoRA or QLoRA is the best starting point for most users.
7. Start the job and follow its progress from **Overview**.
8. Download the trained adapter after the job completes.

For a first test, try `Qwen/Qwen2.5-0.5B-Instruct` with SFT and LoRA on a small dataset.

## Connect a local GPU

Open **Runners**, create a runner, and copy the one-time enrollment token shown by Abiotic Mind. On the GPU computer, run:

```bash
export ABIOTIC_CONTROL_PLANE_URL="http://127.0.0.1:7331"
export ABIOTIC_AGENT_TOKEN="am_agent_..."
./scripts/setup-engine.sh
./scripts/start-agent.sh
```

Use the API address that the GPU computer can reach. The runner will appear online in the **Runners** page and can then be selected for training.

On Windows PowerShell:

```powershell
$env:ABIOTIC_CONTROL_PLANE_URL="http://127.0.0.1:7331"
$env:ABIOTIC_AGENT_TOKEN="am_agent_..."
.\scripts\setup-engine.ps1
.\scripts\start-agent.ps1
```

## Dataset format

The simplest supported format is JSONL with one conversation per line:

```json
{"messages":[{"role":"user","content":"What is photosynthesis?"},{"role":"assistant","content":"Photosynthesis is the process plants use to convert light into chemical energy."}]}
```

Abiotic Mind also supports Alpaca, ShareGPT, plain-text pre-training data, and preference datasets used by DPO, KTO, and ORPO.

## Use cloud GPUs

When cloud training is enabled for your account, choose **Cloud** as the runner while creating a training job. Abiotic Mind provisions the GPU, runs the job, uploads the adapter, and releases the GPU automatically.

If cloud training is not shown, use a local runner or ask the deployment owner to enable cloud capacity for your workspace.

## Use LM Studio

LM Studio models are available for local evaluation. Trainable model weights come from Hugging Face; GGUF files loaded in LM Studio are not used as training sources.

1. Load a model in LM Studio and start its local server on port `1234`.
2. Start the Abiotic Mind bridge:

```bash
./scripts/start-engine.sh
```

3. Open **Evaluate** in Abiotic Mind and select the LM Studio model.

## Google sign-in

If **Continue with Google** appears on the sign-in screen, select it and choose your Google account.

For a self-hosted installation, create a Google OAuth 2.0 Web application, add the web app's exact URL as an authorized JavaScript origin, and start the API with `ABIOTIC_GOOGLE_CLIENT_ID` set to the generated client ID.
