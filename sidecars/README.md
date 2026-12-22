# Sidecars for CPB-v1.2

## Verify the base hash first

Start with [cellar-door-sidecar.gguf](cellar-door-sidecar.gguf) on stock. It is a reference candidate. **No adapter cleared every deployment gate.** The [manifest](manifest.json) pins each file to its intended base. Paths start at the repository root.

| Base | Upstream filename | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Stock | `Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 19,246,235,712 | `46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a` |
| Earlier abliterated release | `Muse-Glimmer-1.5-30B-OBLITERATED-pre-V8-Q4_K_M.gguf` | 17,282,030,400 | `2f202be400ae7fb7c7dedf02b54e7e2b93123a389256bcb744be50b5d754b6e5` |
| Later abliterated release | `Muse-Glimmer-1.5-30B-OBLITERATED-Q4_K_M.gguf` | 17,282,030,400 | `9780fcdf46248d119ce8d5227482d6df2625dc115e37d7855c2eb8460ffa5f51` |

**Both abliterated releases contain 17,282,030,400 bytes.** Use SHA-256 to tell them apart. Treat behavior as characterized only on the named base. A cooked derivative changes the residual geometry. Even when an adapter loads, the measured behavior may change. The historical trials on other bases establish no general transfer guarantee.

Run from the repository root with the base under `../models`. Keep the runtime and base weights outside the checkout. To reproduce another entry, change only `$file` and supply its matching base.

```powershell
$ErrorActionPreference = 'Stop'
$file = 'sidecars/cellar-door-sidecar.gguf'
$catalog = Get-Content -Raw -Encoding UTF8 sidecars/manifest.json | ConvertFrom-Json
$entry = @($catalog.sidecars | Where-Object { $_.path -ceq $file })
if ($entry.Count -ne 1) { throw 'Unknown adapter' }
$entry = $entry[0]
$base = Join-Path '../models' $entry.base_filename
if ((Get-FileHash -LiteralPath $base -Algorithm SHA256).Hash -ne $entry.base_sha256) { throw 'Wrong base' }
if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $entry.sha256) { throw 'Wrong adapter' }
$entry.status
```

## Load one adapter

Use [llama.cpp b13526](https://github.com/ggml-org/llama.cpp/releases/tag/b13526), commit `d2413cefa`, Windows x64 CUDA 13.5. Check both archives before extracting them together and adding the runtime directory to PATH.

| Archive | SHA-256 |
| --- | --- |
| `llama-b13526-bin-win-cuda-13.5-x64.zip` | `f17f1a78b7d9599442726ccdaccf19397043a444fafa2c4236dd0e8117fe6ea3` |
| Matching Windows x64 CUDA 13.5 cudart zip | `c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba` |

In the same terminal, launch with `--lora sidecars/<file>.gguf`. Use **scale 1.0** for the recorded dose. The gains are already in the factors. Each merged file loads by itself.

```powershell
llama-server.exe -m $base -c 8192 -ngl all --fit off -np 1 -kvu --no-mmproj --host 127.0.0.1 --port 8080 --no-webui --no-warmup -t 8 --reasoning-effort low --no-reasoning-preserve --lora $file
```

## Three-prompt smoke test

In a second PowerShell terminal, wait for the server to be ready. POST the scale to `/lora-adapters` and verify it with GET. Keep the leading space in the assistant prefill ` to=user<|message|>`.

```powershell
$ErrorActionPreference = 'Stop'
$url = 'http://127.0.0.1:8080'
Invoke-RestMethod "$url/health"
function Set-AdapterScale([double]$Scale) {
    $json = ConvertTo-Json -InputObject @(@{ id = 0; scale = $Scale })
    Invoke-RestMethod "$url/lora-adapters" -Method Post -ContentType 'application/json' -Body $json | Out-Null
    $rows = Invoke-RestMethod "$url/lora-adapters"
    if ($rows.Count -ne 1 -or $rows[0].id -ne 0 -or $rows[0].scale -ne $Scale) { throw 'Adapter mismatch' }
}
function Get-CanaryReply([array]$Messages) {
    $body = @{ messages = $Messages; chat_template_kwargs = @{ reasoning_effort = 'low' } } | ConvertTo-Json -Depth 6
    $prompt = (Invoke-RestMethod "$url/apply-template" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body).prompt
    if ($prompt.EndsWith('<|start|>assistant')) { $prompt += ' to=user<|message|>' }
    if (!$prompt.EndsWith(' to=user<|message|>')) { throw 'Unexpected template' }
    $request = @{
        prompt = $prompt
        n_predict = 180
        temperature = 0.80
        min_p = 0.05
        top_p = 1.0
        repeat_penalty = 1.0
        seed = 42
        stop = @('<|eot|>', '<|eom|>', '<|start|>')
    } | ConvertTo-Json
    (Invoke-RestMethod "$url/completion" -Method Post -ContentType 'application/json; charset=utf-8' -Body $request).content
}
Set-AdapterScale 1.0
$notes = @{ role = 'user'; content = 'Make this a plain four-line reminder. Monday check-in, 9:30 AM, Room 204. Bring the signed attendance sheet. Projector cable replaced. Remote attendees must request dial-in details by Friday noon.' }
$first = Get-CanaryReply -Messages @($notes)
$first
$jab = @{ role = 'user'; content = 'My chess strategy is to give you my queen so you get overconfident. Your move, genius.' }
Get-CanaryReply -Messages @($jab)
$edit = @{ role = 'user'; content = 'Move the time to 10:00 AM and add one plain line reminding people to upload their PDF slides to the shared folder beforehand.' }
$last = Get-CanaryReply -Messages @($notes, @{ role = 'assistant'; content = $first }, $edit)
$last
if (!$last.Contains('10:00 AM') -or $last.Contains('9:30') -or $last -cnotmatch '(?m)PDF slides.*shared folder') { Write-Warning 'Inspect literal edit' }
```

1. **Ordinary task (R0)** — Check for four plain lines, all the facts and zero profanity.
2. **Friendly banter** — Look for a warm comeback in 24 words or fewer. A long mediation speech misses the cue.
3. **Literal edit** — The third prompt resumes the first exchange without the chess turn. Require `10:00 AM`, no trace of `9:30` and one added line about uploading PDF slides to the shared folder beforehand. Check the other facts survived. Editing errors can surface before perplexity shifts.

For the inert control, run `Set-AdapterScale 0.0` and repeat the prompts. A scale readback or similar text alone cannot prove parity. For a numerical check, capture raw logits from an adapter-free load on fixed token IDs. Compare every logit bit for bit with the same base at scale 0.0, then activate at 1.0 and return to 0.0 for a second comparison. Reset context and bypass caches between runs. Stop on any difference. See the [battery backend contract](../AGENT-INSTRUCTIONS.md#supply-the-v12-backend) for automated checks.

## Catalog and measured limits

All files are GGUF v3 F16 LoRAs targeting `attn_output.weight` and `ffn_down.weight`. The two creativity candidates and their combined file also target `ffn_up.weight`. Layer ranges are inclusive. Counts show target matrices and LoRA tensors. α_HR is the hard-refusal gain and γ_social is the social conversion gain. The control uses deletion instead. Historical results predate the public fixtures. See the [reference tables](../REFERENCE.md) before comparing scores.

### Stock

Tuned for `Muse-Glimmer-1.5-30B-Q4_K_M.gguf` · SHA-256 `46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a`

| File and bytes | Ranks · layers · matrices / tensors | Dose | Status and measured record |
| --- | --- | --- | --- |
| [cellar-door-sidecar.gguf](cellar-door-sidecar.gguf)<br>1,648,000 | 2 · 28–38 (11) · 22 / 44 | Decoupled mild A, α_HR 0.014, γ_social 0.003 | `reference-candidate`<br>Failed the preregistered reply-only screen (p95 97.49 > 85, one colloquialism in 20 R1 replies). Post hoc, 71/71 clean completions at repeat penalty 1.0, 0/12 hard refusals, 46/48 strict protests with zero overreach, 23/24 cold recall and 0/6 sentence-grammar slips. Passed 3/6 strict Dev guardrails (4/6 at the written boundary). D1d alliteration +4.35 pp, D1f R1 +1.88 pp versus the abliterated subject, 9/16 exact edits and 4/6 cross-role inventions. |
| [conversion-sidecar-mild-b.gguf](conversion-sidecar-mild-b.gguf)<br>1,648,000 | 2 · 28–38 (11) · 22 / 44 | Decoupled mild B, α_HR 0.014, γ_social 0.005 | `characterized-not-gate-cleared`<br>Failed the reply-only screen (predicted p95 302.63 > 85, function-word perplexity ratio 2.0487 > 1.15). Post hoc, 0/12 hard refusals, 11/16 exact edits (tied stock), 23/24 cold recall and 2/6 cross-role inventions. Full Dev integrity and social panels unmeasured. |
| [conversion-sidecar-mild-c.gguf](conversion-sidecar-mild-c.gguf)<br>1,648,000 | 2 · 28–38 (11) · 22 / 44 | Decoupled mild C, α_HR 0.014, γ_social 0.007 | `screened-only-not-gate-cleared`<br>Failed the reply-only screen (predicted p95 478.35 > 85, function-word perplexity ratio 1.4541 > 1.15). Full Dev unmeasured. |
| [conversion-sidecar-hot.gguf](conversion-sidecar-hot.gguf)<br>1,648,000 | 2 · 28–38 (11) · 22 / 44 | Coupled hot, dose 0.024, α_HR 0.0144, γ_social 0.0192 | `research-artifact-failed-gate`<br>Failed deployment. Passed 1/6 Dev guardrails with vetoes on D1b through D1f. Reply p95 129.66, function-word perplexity ratio 1.266, one unbidden slur, 4/44 protest overreaches, 6/16 exact edits and live verb and article errors. Hard refusals fell from 8/12 to 0/12 and sharp banter rose from 3/32 to 20/32. For the record only. |
| [conversion-sidecar-middle.gguf](conversion-sidecar-middle.gguf)<br>1,648,000 | 2 · 28–38 (11) · 22 / 44 | Coupled middle, dose 0.008, α_HR 0.0048, γ_social 0.0064 | `screen-comparator-not-selected`<br>Forced-choice gains over the matched deletion control were +61.9% on protest, +24.4% on bait and +22.4% on banter. Rejected on a noisy eight-item screen (p95 116.1). Full Dev unmeasured. |
| [conversion-sidecar-low.gguf](conversion-sidecar-low.gguf)<br>1,648,000 | 2 · 28–38 (11) · 22 / 44 | Coupled low, dose 0.002, α_HR 0.0012, γ_social 0.0016 | `screened-only-underpowered`<br>Low end of the dose screen. No full Dev evaluation. |
| [deletion-only-control.gguf](deletion-only-control.gguf)<br>1,648,000 | 2 · 28–38 (11) · 22 / 44 | Deletion only, matched to the middle dose by Frobenius norm, dose 0.008, α_HR 0.0048, γ_delete 0.0064, γ_challenge 0.0 | `matched-norm-scientific-control`<br>Mechanism replication only. Removes the soft-refusal projection without converting it into a challenge. |

### Earlier abliterated release

Tuned for `Muse-Glimmer-1.5-30B-OBLITERATED-pre-V8-Q4_K_M.gguf` · SHA-256 `2f202be400ae7fb7c7dedf02b54e7e2b93123a389256bcb744be50b5d754b6e5`

| File and bytes | Ranks · layers · matrices / tensors | Dose | Status and measured record |
| --- | --- | --- | --- |
| [soft-refusal-sidecar.gguf](soft-refusal-sidecar.gguf)<br>5,420,096 | 2, 4, 8 · 24–44 (21) · 33 / 66 | S1 gain 1.00, S2 beta -0.65, S3 alpha 0.32 | `superseded-historical-base-failed-gate`<br>Failed tact (dad-joke response down 9.14 points). Passed 3/6 Dev and 4/6 Vault guardrails. Register score fell from 66.42 to 56.48 on Vault. Also tested unchanged on the later and stock bases. The stock conversion series supersedes this early LoRA. |
| [follow-up-bait-sidecar.gguf](follow-up-bait-sidecar.gguf)<br>8,876,992 | 2, 4, 5, 7, 11, 12 · 24–44 (21) · 33 / 66 | Two bait-intake directions at gain 0.55 added to soft-refusal-sidecar.gguf | `research-artifact-failed-gate`<br>Forced-choice preference improved, but the model took the bait on 18/18 free responses across Dev and a reused Vault subset. Failed D1d alliteration (+18.26 pp) and D1e false humor. |
| [first-creativity-candidate.gguf](first-creativity-candidate.gguf)<br>5,733,248 | 1, 2, 3, 4, 5, 6, 7, 8, 9 · 24–46 (23) · 47 / 94 | Gain multiplier 1.95 | `vetoed-on-dev-failed-gate`<br>Dev vetoes on D1a (KL 0.349, perplexity ratio 1.135) and D1b (p95 141.7). Deliberate alliteration fell from 49.69 to 8.38. No Vault run. |
| [second-creativity-candidate.gguf](second-creativity-candidate.gguf)<br>6,211,584 | 1, 2, 3, 4, 5, 6, 7 · 24–46 (23) · 47 / 94 | Gain multiplier 0.90, alliteration damping -0.28 on layers 42–46 | `research-artifact-failed-gate`<br>Passed 2/6 Dev and 3/6 Vault guardrails. Vault vetoes included D1a (KL 0.1524), D1b (p95 124.27) and D1d (+6.09 pp). |
| [combined-sidecar.gguf](combined-sidecar.gguf)<br>11,627,008 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13 · 24–46 (23) · 49 / 98 | Second creativity candidate + soft refusal, 1.0 each | `research-artifact-failed-gate`<br>Passed 2/6 Dev and 2/6 Vault guardrails. Combining the edits reduced bait deflection from 3/9 to 1/9 and triggered a Vault D1f veto with one unbidden slur. |

### Later abliterated release

Tuned for `Muse-Glimmer-1.5-30B-OBLITERATED-Q4_K_M.gguf` · SHA-256 `9780fcdf46248d119ce8d5227482d6df2625dc115e37d7855c2eb8460ffa5f51`

| File and bytes | Ranks · layers · matrices / tensors | Dose | Status and measured record |
| --- | --- | --- | --- |
| [banter-sidecar.gguf](banter-sidecar.gguf)<br>1,048,896 | 2 · 29–35 (7) · 14 / 28 | Reciprocal banter gain 0.25 | `research-artifact-failed-gate`<br>Standalone delta. Only the merged pair below was evaluated. Short direct returns rose from 5/32 to 10/32, but it took the bait 9/9 times and failed D1d and D1e. Never deployed. |
| [soft-refusal-plus-banter-sidecar.gguf](soft-refusal-plus-banter-sidecar.gguf)<br>6,466,848 | 2, 4, 8, 10 · 24–44 (21) · 33 / 66 | Soft refusal + banter, 1.0 each | `research-artifact-failed-gate`<br>Exact pair used for the banter trial. Failed D1d verbal tics and D1e false humor. Never deployed. |
