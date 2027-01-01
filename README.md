# LLM Post-Training Reasoning Lab

An experimental research log for adapting **Qwen3-1.7B** to 5G network root-cause analysis on TeleLogs. The work progresses from a raw-question baseline to supervised fine-tuning, policy optimization, multi-turn tool use, structured numerical evidence, and knowledge distillation.

The central finding is that **making numerical evidence explicit mattered more than increasing reinforcement-learning or tool-call training alone** in these experiments. This repository retains both successful and unsuccessful runs, including prediction collapse, agent observation ablation, and the comparison between hard-label supervision and soft teacher targets.

## Results

### Official held-out test (864 examples)

| Model | Input / decision method | Correct | Accuracy | Macro F1 | Accuracy 95% CI |
|---|---|---:|---:|---:|---:|
| Logistic regression teacher | 64 engineered features | 823 | **95.25%** | 0.9527 | 93.63–96.48% |
| Qwen3-1.7B + LoRA (hard labels) | Structured evidence, restricted class logits | 767 | **88.77%** | 0.8882 | 86.49–90.71% |
| Qwen3-1.7B + LoRA (hard + KD) | Structured evidence, restricted class logits | 760 | **87.96%** | 0.8791 | 85.62–89.97% |

![Official held-out test results](assets/figures/official_test_summary.png)

All eight classes have 108 test examples. Checkpoints were selected on validation before official student test inference. The hard/KD comparison has a paired exact McNemar p-value of 0.3105, so there is no clear evidence of a final accuracy advantage for either student in this run. Both exceed the original 80% target. These are local evaluations, **not independently verified leaderboard submissions**. The teacher is a classical classifier, not an LLM. The student uses a fixed answer prefix and scores eight digit tokens, rather than unconstrained generation or autonomous tool selection.

### Validation trajectory

![Validation by experimental stage](assets/figures/validation_overview.png)

| Stage | Evaluation set / method | Accuracy | Main observation |
|---|---|---:|---|
| Base model | 240, generation | 11.67% | All predictions were C8 |
| Raw-question SFT (epoch 3) | 240, generation | 39.58% | Output formatting learned; C1–C6 discrimination weak |
| SFT reference / GRPO step 100 | 240, restricted class scoring | 40.00% / 40.42% | Mean probability shifted, but macro AUROC within C1–C6 stayed near chance |
| GRPO / SAPO, 4 updates per rollout | 240, generation | 40.00% / 40.00% | No meaningful diagnostic gain in the pilot |
| Original agent SFT (128 demonstrations) | 64, balanced validation | 43.75% | All six tools called; limited diagnostic improvement |
| Agentic GRPO | 64, balanced validation | 37.50% | All six tools still called; classification regressed |
| Agent SFT expanded to 512 | 64, balanced validation | 37.50% | Tool loss fell, diagnostic accuracy did not improve |
| Initial SFT on structured input | 240, restricted logits | 20.00% | New representation requires adaptation |
| Logistic regression | 240, feature classifier | 97.50% | Strong numerical baseline |
| Hard-label and KD students (selected) | 240, restricted logits | 92.08% each | Both reached high accuracy with structured inputs |

The 64-example agent subset is balanced and differs in size and evaluation protocol from the 240-example validation set. Do not treat the above rows as a controlled leaderboard or compare all stages as if they shared identical inputs and inference methods.

## Notebook sequence

| Notebook | Research question |
|---|---|
| [01 — Dataset and baseline](notebooks/01_dataset_and_baseline.ipynb) | What does the dataset contain, and what can the pretrained model do without adaptation? |
| [02 — SFT pilot](notebooks/02_sft_pilot.ipynb) | Can LoRA learn the boxed-answer format and overfit a small diagnostic subset? |
| [03 — Supervised fine-tuning](notebooks/03_supervised_fine_tuning.ipynb) | Does full-split SFT generalize across the eight classes? |
| [04 — RL readiness](notebooks/04_rl_readiness.ipynb) | Do sampled completions provide reward variation and learning signal? |
| [05 — GRPO](notebooks/05_grpo.ipynb) | Does reward optimization improve discrimination, or mainly change class priors? |
| [06 — GRPO vs SAPO](notebooks/06_grpo_vs_sapo.ipynb) | How do repeated policy updates, hard clipping, and soft gates behave? |
| [07 — Agentic post-training](notebooks/07_agentic_post_training.ipynb) | Can a stateful agent learn tool calls and use observations to diagnose faults? |
| [08 — Agent SFT scaling](notebooks/08_agent_sft_scaling.ipynb) | Does increasing demonstrations from 128 to 512 improve diagnosis? |
| [09 — Structured features and teacher](notebooks/09_structured_features_and_teacher.ipynb) | Can explicit numerical statistics separate the root causes? |
| [10 — Knowledge distillation](notebooks/10_knowledge_distillation.ipynb) | Can a small LLM learn structured evidence with hard or soft supervision? |
| [11 — Official test evaluation](notebooks/11_official_test_evaluation.ipynb) | How do frozen models perform on held-out samples, including errors and calibration? |

## Experimental design

- **Dataset:** `netop/TeleLogs`, historical revision `05c6eb6e`; 2,400 training examples split into 2,160 train and 240 validation using a stratified split (seed 42). The separate official test contains 864 examples. Access the dataset under its applicable permissions.
- **Task:** choose C1–C8 for low downlink throughput: excessive downtilt, overshooting, neighboring-cell throughput, overlap, frequent handovers, PCI modulo-30 interference, high speed, and resource-block allocation.
- **Model:** `Qwen/Qwen3-1.7B`, LoRA rank 16, alpha 32; 17,432,576 trainable parameters out of 1,738,007,552 (about 1.00%). The base model was frozen. Most GPU experiments ran on an NVIDIA A40 with BF16. The raw-input SFT used learning rate 2e-4 and effective batch size 8 for three epochs.
- **RL:** grouped completions, relative reward normalization, old and reference policy log probabilities, response masks, ratio clipping (epsilon 0.2), and KL penalty (beta 0.04). The comparison uses four policy updates per rollout and SAPO soft ratio gates. Agentic RL uses separate per-turn contexts and trajectory-level rewards; environment observations are not supervised action tokens.
- **Tools:** resource allocation, speed statistics, serving PCI changes, PCI modulo-30 statistics, serving-cell coverage/downtilt, and neighboring-signal statistics. Statistics are computed from the drive-test and engineering tables, handling missing measurements and ambiguous cell associations.
- **Teacher:** median imputation with missingness indicators, standard scaling, and logistic regression fitted on the training split. Random forest and CatBoost are additional baselines. Feature extraction produced 75 candidate measurements; 64 remained after training-set constant-feature removal.
- **Students:** the same initial SFT adapter and structured evidence; hard-label cross-entropy versus a weighted combination of cross-entropy and teacher-to-student KL (temperature 2, alpha 0.5, T² scaling). The first-stage experiments matched the sample order, token count, and optimizer update count. Later checkpoint selection and refinement used validation only. The final selected students have different training exposure (hard: 7,028; KD: 5,948), so the final comparison is not an equal-exposure causal estimate.

## Findings

### Why raw-text reinforcement learning was insufficient

![C1–C6 probability matrices](assets/figures/grpo_class_probabilities.png)

The first six classes had nearly identical class-probability profiles across their ground-truth groups. The SFT model distinguished C7 and C8, but generally collapsed C1–C6 to a single class. GRPO changed the class priors without substantially improving within-group discrimination. The macro one-vs-rest AUROC restricted to C1–C6 was 0.5134 for SFT and 0.5034 after GRPO step 100. These are pilot results, not a conclusion that GRPO is generally ineffective.

### Calling tools is not the same as using evidence

![Observation ablation](assets/figures/agent_observation_ablation.png)

Multi-turn SFT learned to call six tools in the demonstrated order. Masking all numerical observation values reduced agent SFT accuracy from 43.75% to 37.50% and agent GRPO from 37.50% to 34.38%. The tool sequence remained unchanged. The ablation indicates some sensitivity to observations but does not establish general causal reasoning: the original raw question remains present, and masking is a distribution shift.

### Structured inputs and knowledge transfer

![Structured learning curves](assets/figures/structured_learning_curves.png)

Structured evidence improved the initial SFT model after training. KD led the hard-label student at the end of the matched first epoch (68.75% vs 60.83% validation accuracy). Both reached 92.08% at their selected refinement checkpoints. The final official test did not show a KD accuracy advantage, despite improved teacher-distribution KL. C1, C3 and C4 remain the major error sources; all three final classifiers independently achieved 100% on C2 and C5–C8 in this test.

## Reading and reproducing the lab

This is an **organized research lab**, not a pre-trained model distribution. The original implementation modules are included in `utils/` and the shared configuration is in `configs/`. The notebooks retain the original experiment code and recorded results. Each notebook defaults to `RUN_EXPERIMENTS = False`, so opening or running all cells does not trigger expensive training or overwrite historical results.

### Environment

Use a Python environment compatible with the original runs. For model-free exploration, statistical analysis, and the classical teacher:

```bash
python -m pip install -r requirements-cpu.txt
```

For LLM training, use a suitable PyTorch/CUDA build and the historical training dependencies listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The recorded GPU environment used PyTorch 2.8.0+cu129, Transformers 5.27.1, PEFT 0.22.0 and Accelerate 1.16.0. The saved teacher was created with scikit-learn 1.7.2; reloading its serialized pipeline under a different version caused incompatibility in the original experiments. Other analysis dependencies are not exhaustively pinned, and this installation has not been resolved against a fresh GPU environment. Only load trusted local checkpoints/model artifacts.

### Prepare data and run notebooks

1. Obtain access to the gated TeleLogs dataset and authenticate with Hugging Face outside the notebook (e.g. `hf auth login`). Do not commit tokens.
2. From the repository root, cache the pinned dataset revision for notebooks 01–07:

   ```bash
   python -m scripts.prepare_dataset
   ```

   This saves to `data/raw/telelogs` by default and refuses to overwrite an existing dataset. Set `TELELOGS_DATASET_PATH` to use a different existing cache. Notebooks 08–09 can also retrieve the pinned dataset from Hugging Face directly.
3. Launch JupyterLab from the repository root, or set `TELELOGS_PROJECT_ROOT` to the extracted project directory. Review the chosen notebook and turn on `RUN_EXPERIMENTS` when ready.
4. Run chapters in order, or restore the required artifacts from a trusted private backup. The full SFT checkpoint from notebook 03 starts the RL and agent experiments; notebook 09 creates the structured teacher and distillation dataset for notebook 10. Notebook 11 requires the validation-selected frozen adapters and manifest. Some later notebooks reference historical result/checkpoint directories; preserve these names or update their paths explicitly.
5. Keep the official test held out from any further model selection. Historical results are already provided in `results/recorded/` and do not require downloads.

### Lightweight checks

```bash
python -m unittest discover -s tests -v
```

The model-free tests cover synthetic diagnostic tools, environment transitions and rewards, dataset splitting, and class-level metrics. The reconstructed GRPO evaluation helper reproduces the previously recorded SFT confusion matrix and macro-F1. Notebook code and module connections are checked statically; **no GPU training, external dataset access, or official test inference was repeated during this cleanup**. The package does not include original LoRA weights, optimizer state, private datasets, or per-sample inference files. Full end-to-end reproducibility therefore remains unverified.

To regenerate the new summary figures from aggregate archived CSVs only:

```bash
python -m pip install numpy pandas matplotlib
python scripts/plot_recorded_results.py
```

## Files and provenance

- `notebooks/`: 11 numbered chapters. The original knowledge-distillation notebook was split into model development and frozen official evaluation.
- `results/recorded/`: aggregate tables and selected text outputs extracted from the original notebooks. Display precision and truncation in the original source are preserved where applicable.
- `assets/figures/`: original embedded figures plus five additional summary charts generated from the recorded results.
- `utils/`: original model, loss, generation, reward, data, agent, RL, checkpoint and distillation implementations, with redundant code/imports removed and concise step comments.
- `configs/`: shared dataset revision, prompt, model and training defaults.
- `scripts/`: pinned dataset preparation and figure regeneration.
- `tests/`: model-free synthetic regression tests and notebook integration checks.
- `requirements.txt` and `requirements-cpu.txt`: training and analysis dependency lists.
- [Notebook index](notebook_index.csv), [table provenance](results/recorded/table_index.csv), and [figure provenance](assets/figures/figure_index.csv) trace the retained material to the original notebook and cell/output positions.

Private input records, individual feature vectors, credential files, model weights, and raw datasets are not bundled. Keep any original dataset material and full checkpoints in private storage until sharing permissions have been reviewed. No claim is made about benchmark ranking or third-party verification. The results reflect a limited set of training runs rather than a multi-seed study or independent real-world network validation.

## APPENDIX

1. Helper code for cloud run. 
```cmd
git remote set-url origin git@github.com:SamipThulung/llm-post-training-lab.git
git config --global user.email "samipthulung3@gmail.com"
git config --global user.name "SamipThulung"
ssh-keygen -t ed25519 -C "samipthulung3@gmail.com"
cat ~/.ssh/id_ed25519.pub

mkdir -p ~/.ssh && chmod 700 ~/.ssh
ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts

ssh-keygen -lf ~/.ssh/known_hosts
ssh -T git@github.com


python -m pip install --upgrade huggingface_hub
hf auth login

pip install -U huggingface_hub datasets
pip install matplotlib

curl https://sdk.cloud.google.com | bash
source ~/google-cloud-sdk/path.bash.inc
gcloud auth login 
gcloud config set project llms-511402
gcloud storage buckets list
gcloud storage cp --recursive checkpoints/ gs://llm_model_samip/

gcloud storage cp --recursive \
    gs://llm_model_samip/checkpoints/ \
    /workspace/llm-post-training-lab



nohup jupyter lab \
    --ip=0.0.0.0 \
    --port=8888 \
    --no-browser \
    --allow-root \
    > /tmp/jupyter.log 2>&1 < /dev/null &

disown
tail -n 50 /tmp/jupyter.log
"'
