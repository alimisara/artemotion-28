# Shared research interfaces

Use `research/setup` as the common base for `research/st1`, `research/st2`, and `research/st3`. Branch from the setup commit after fetching it. Keep task-specific code in the corresponding subdirectory under `research/` so that each task can be integrated independently.

| Module | Interface |
|---|---|
| `research.data` | `load_annotations(root)` returns the released schema. `emotion_rows(frame)` filters the eight emotions and adds integer `positive`. `sentiment_groups(frame)` returns `split,painting,language,k,n,p_positive` with at least five mappable votes. `load_phase(root, task, phase)` returns the prediction input in source order. |
| `research.data` | `painting_folds(train, n_splits=5, seed=42)` returns a deterministic painting-to-fold manifest. Join on painting with a many-to-one check. Folds balance painting counts, so report language support separately. |
| `research.metrics` | ST1 passes real rows with `language,emotion,label` to `st1_scores` and uses `st1_decoy_check` for aligned paired labels. Use `min_captions=50` for Evaluation support. ST2 passes matched triples with `k,n,p_positive,source_p_positive` to `st2_scores`. Use `evaluation=True` for the documented support-filter interpretation. ST3 passes matched `painting,language,k,n,p_positive` rows to `st3_scores`. Join gold counts from the validation split only when scoring. |
| `research.submission` | Pass the phase DataFrame and a mapping of official CSV filenames to prediction DataFrames to `validate_submission` or `write_submission`. Verify an existing archive with `validate_zip`. ST1 validation checks structure and coverage, while the image-conditioning check belongs in scoring. |
| `research.clip` | `clip_features(root / "images", names, cache_dir)` returns a dictionary from each relative path to a normalized float32 vector. ST1 looks up the actual image on each phase row, decoys included. ST3 joins the vector by the released image path. Model and image processor downloads occur on cache misses. Cache identity includes image bytes, revision, dependency versions and device family. |
| `research.runtime` | `set_seed(seed)`, `run_manifest(root, seed=seed, inputs=[...])`, and `save_manifest(path, manifest)`. Add model configuration, GPU, phase, metric protocol, timing and seed-specific scores before saving the experiment manifest. |

Use the official ST1 ranking metric as the main model selection diagnostic. Its weighted F1 and accuracy here are macro averages over the ranked languages. ST2 JSD in bits and pooled shift correlation are local secondary diagnostics. The server aggregation for secondary metrics is not published. ST3 returns per-painting contrast and per-language loss for uncertainty analysis. Metric functions expect an already validated one-to-one join of predictions and scoring rows.

## Colab and storage

Open `notebooks/colab_setup.ipynb` from a fresh runtime and select the desired branch. Record the resolved Git commit. For exact checkout in future runs, select the recorded commit in your already cloned checkout. Install the pinned CPU requirements or the optional CLIP requirements. Select a GPU runtime for frozen encoder runs. The shared notebook installer constrains the existing PyTorch wheel versions and checks CUDA before and after installing vision dependencies. If a session already has a CPU wheel, start a fresh GPU runtime. Enable the one-image smoke check before full extraction. `notebooks/exploratory_data_analysis.ipynb` runs with the standard scientific Python stack in Colab.

Keep active job scratch on the VM and use distinct Drive run directories for experiment configs, fold manifests, final checkpoints, and prediction ZIPs. Share the CLIP cache directory across task sessions using the same dependency versions and device family. Keep labels in the official checkout and save only derived artifacts needed for the research record.

Run the lightweight CPU checks from the repository root with `python -B -m unittest discover -s research -p 'test_*.py'`. For integration, review the branch diff, run the checks, and merge the setup commit into your fork's main branch. Use the same setup commit as the parent for all three subtask branches.

## Development scoring controls

These CPU checks use only official training data for the priors and score the released Development rows. They provide benchmarks for checking the shared scorer.

| Task | Control | Local Development score |
|---|---|---|
| ST1 | Always predict the training majority emotion for the caption language | 0.06765 language-macro F1 on real rows |
| ST2 | Official 0.55 source/prior blend | 0.79538 bits under the Development hierarchy |
| ST3 | Vote-pooled training prior by language | 0.36439 contrast and 0.86776 bits |

The ST1 control provides a floor for the text experiments. A ranked multimodal run must pass the image-conditioning check.

## Swahili experiments

Use the exact identifier `Swahili`. Keep multilingual transfer data in the official training partition and report language support and task-wide metrics. Both ST1 and ST3 use `research.siglip.siglip_features(root / "images", names, image_cache_dir)`. Set the same cache directory, dependency versions and device family in both Colab sessions. The module uses pooled SigLIP 2 vision states at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` and emits normalized float32 vectors. The pinned fixed-resolution SigLIP 2 checkpoint uses the convolutional SigLIP vision model and fixed-size SigLIP image processor. NaFlex checkpoints declare a different vision model type and use flattened-patch inputs. The cache versions this distinction, namespaces SigLIP 2 and CLIP separately, and writes each image atomically. A cache hit uses the installed vision dependencies without loading weights.
