# ArtEmotion-28 research

- Keep official files unchanged. Put shared Python code in `research/`, notebooks in `notebooks/`, and subtask code on its own branch under `research/st1/`, `research/st2/`, or `research/st3/`.
- Use painting IDs for grouped folds. During Development fit on official train only and reserve validation for comparison. Exclude catch-all emotions before calculating sentiment counts. Keep the official evaluation units and report support.
- For ST1, predict every phase row and keep text inference deterministic. Evaluate image conditioning on locally paired Development decoys. For ST2, construct features from revealed source rows only. For ST3, use pixels and target language at inference.
- Record seed, Git commit, input hashes, resolved dependencies, model revisions, split manifest, configuration and metric protocol. Pair model comparisons on paintings. Distinguish measured scores, official numbers and hypotheses. Observe the organizer rules for external annotations and staged release.
- Use Codex Cloud for lightweight checks and Colab for GPU work. Keep temporary files outside tracked source and store durable outputs in versioned Drive run directories. Read `research/README.md` for public interfaces and handoff.
