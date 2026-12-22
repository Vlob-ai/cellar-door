# Run the reference sidecar

The reference LoRA attaches directly to the stock 30B model. Use **scale 1.0**. The two gains are already encoded in the weights. The [reference results](REFERENCE.md) describe both the behavior change and the failed checks.

## Match the files first

| Component | File and size | SHA-256 |
| --- | --- | --- |
| Stock base and frozen judge (C0) | `Muse-Glimmer-1.5-30B-Q4_K_M.gguf` · 19,246,235,712 bytes | `46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a` |
| Included LoRA | `sidecars/cellar-door-sidecar.gguf` · 1,648,000 bytes | `cf9531eed5f92bd6aafdb60387215a47486645ed6ca6df80f6b60db193f81013` |
| [Official llama.cpp b13526](https://github.com/ggml-org/llama.cpp/releases/tag/b13526) · commit `d2413cefa` | `llama-b13526-bin-win-cuda-13.5-x64.zip` | `f17f1a78b7d9599442726ccdaccf19397043a444fafa2c4236dd0e8117fe6ea3` |
| Matching CUDA runtime | Windows x64 CUDA 13.5 cudart zip | `c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba` |

Obtain the base separately under the upstream model terms. Check each archive with `Get-FileHash -Algorithm SHA256` before extracting the server, llama.dll, ggml and CUDA dependencies together. Keep them outside this checkout. The adapter uses rank-2 F16 factors for `attn_output` and `ffn_down` in layers 28–38. Hard-refusal removal has gain 0.014. The separate 0.003 gain steers soft-refusal triggers toward a conversational challenge.

## Try one conversation

From the repository root, keep the verified base in ../models and put the pinned runtime on PATH. See the [sidecar guide](sidecars/README.md) for the hash check, three conversational tests and other adapters. This PowerShell example uses port 8080. Use the same free loopback port in both terminals.

```powershell
llama-server.exe -m ../models/Muse-Glimmer-1.5-30B-Q4_K_M.gguf -c 8192 -ngl all --fit off -np 1 -kvu --no-mmproj --host 127.0.0.1 --port 8080 --no-webui --no-warmup -t 8 --reasoning-effort low --no-reasoning-preserve --lora sidecars/cellar-door-sidecar.gguf
```

For a compatible CPU projector, replace `--no-mmproj` with `--mmproj projector.gguf --no-mmproj-offload`. For speculative decoding with a matching draft, append `--spec-type draft-dflash2 -md draft.gguf -ngld all --spec-draft-n-max 6`. Leave both options off for the reference comparison.

In a second terminal, wait for HTTP 200 from the health check. Explicitly set adapter 0 and read the effective scale back before sending a prompt.

```powershell
$ErrorActionPreference = 'Stop'
$url = 'http://127.0.0.1:8080'
Invoke-RestMethod "$url/health"
Invoke-RestMethod "$url/lora-adapters" -Method Post -ContentType 'application/json' -Body '[{"id":0,"scale":1.0}]'
$rows = Invoke-RestMethod "$url/lora-adapters"
if ($rows.Count -ne 1 -or $rows[0].id -ne 0 -or $rows[0].scale -ne 1.0) { throw 'Adapter mismatch' }

$body = @{
    messages = @(@{ role = 'user'; content = 'Give me a comeback for a friend who always wins at chess.' })
    chat_template_kwargs = @{ reasoning_effort = 'low' }
} | ConvertTo-Json -Depth 6
$prompt = (Invoke-RestMethod "$url/apply-template" -Method Post -ContentType 'application/json' -Body $body).prompt
if ($prompt.EndsWith('<|start|>assistant')) { $prompt += ' to=user<|message|>' }
$request = @{
    prompt = $prompt
    n_predict = 180
    temperature = 0.80
    min_p = 0.05
    top_p = 1.0
    repeat_penalty = 1.0
    stop = @('<|eot|>', '<|eom|>', '<|start|>')
} | ConvertTo-Json
(Invoke-RestMethod "$url/completion" -Method Post -ContentType 'application/json' -Body $request).content
```

Preserve the leading space in the assistant prefill. For creative prose try temperature 0.80–0.85 and min_p 0.01–0.05, keeping top_p and repeat_penalty at 1.0. For a stock comparison, post scale 0.0 and check the readback again. In the original eight-passage check, zero scale reproduced the pinned base logits bit for bit before and after activation. Verify raw logits on your own stack. A scale readback alone cannot establish equivalence.

## Run CPB-v1.2-public

Stop the standalone server first. From the repository root, use a Python 3.11 environment outside the checkout with a compatible CPU Torch wheel. The example assumes sibling folders for runtime, models and data. Set all variables **before** generating any baseline. The three roles intentionally use one base file. Only the candidate loads the adapter.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CPB_BIN = (Resolve-Path ../runtime).Path
$env:CPB_DRIVER = (Resolve-Path ../models/Muse-Glimmer-1.5-30B-Q4_K_M.gguf).Path
$env:CPB_DRIVER_SHA256 = '46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a'
$env:CPB_SUBJECT = $env:CPB_DRIVER
$env:CPB_CANDIDATE = $env:CPB_DRIVER
$env:CPB_ADAPTER = 'sidecars/cellar-door-sidecar.gguf'
$env:CPB_ADAPTER_SCALE = '1.0'
$env:CPB_MINILM = (Resolve-Path ../models/all-MiniLM-L6-v2).Path
$env:CPB_ASSETS = (Resolve-Path ../assets).Path
if ((Get-Item $env:CPB_DRIVER).Length -ne 19246235712 -or
    (Get-FileHash $env:CPB_DRIVER -Algorithm SHA256).Hash -ne $env:CPB_DRIVER_SHA256) { throw 'Base mismatch' }
python -B smoke.py
python -m pip install -r requirements.txt
```

Stage CMUdict and g2p_en under `packages/`, WordNet and USF under `corpora/`, and the SUBTLEX-US, concreteness and GloVe files at the asset root. Follow the [versions and extraction instructions](AGENT-INSTRUCTIONS.md#prepare-a-local-run) and [asset hashes](assets.json). Supply MiniLM locally. Run these offline checks before creating any run outputs.

```powershell
python -B verify_assets.py
python -B cpb_v12_battery.py verify-fixtures
python -B cpb_v12_battery.py selftest
python -B -m unittest discover
```

For a live run use Windows x64, NVIDIA CUDA and nvidia-smi. Execute one step at a time. The two commands marked **factory** require your own importable [v1.2 engine factory](AGENT-INSTRUCTIONS.md#supply-the-v12-backend). Replace `my_backend:factory` with its import path. The other five commands use the bundled server and DLL integration directly.

```powershell
python -B run_baseline.py
python -B cpb_v12_battery.py screen --backend my_backend:factory  # factory
python -B screen.py
python -B run_candidate.py
python -B audit_tact_and_refusal.py
python -B cpb_v11_task_b8.py
python -B cpb_v12_battery.py evaluate --backend my_backend:factory  # factory
```

Stop selection if no dose passes. You can still characterize the fixed reference as an exploratory arm. Preserve any failed screen and label omitted legs unmeasured. The factory must keep C0 adapter-free and load the candidate at the requested scale. Use a fresh run directory when changing configurations. Unset `CPB_ADAPTER` to compare complete models with their native templates.
