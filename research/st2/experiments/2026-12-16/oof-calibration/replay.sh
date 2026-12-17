#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
work=$(mktemp -d)
echo "Experiment directory $work"
cd "$work"
export PYTHONPATH="$root:$here:$root/research/st2/experiments/2026-12-15/work-reproduction"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for folder in research tables annotations phase_inputs results; do ln -s "$root/$folder" "$folder"; done
cp "$here/base69175.zip" .
run_model() {
    python "$1" cv
    python "$1" predict
    python "$1" evaluate
}
if [[ ${1:-} == full ]]; then
    train="$root/research/st2/experiments/2026-12-15/work-reproduction"
    run_model "$train/cv_st2.py"
    for model in panel_cv multi fusion; do python "$train/$model.py" cv; done
    python "$train/stack.py" select
    run_model "$train/final_cv.py"
    for model in branches semantic transfer; do run_model "$here/$model.py"; done
    python "$here/paired.py"
fi
run_model "$here/dot_cv.py"
python "$here/dot_paired.py"
run_model "$here/refine.py"
python "$here/refine_paired.py"
run_model "$here/adaptive.py"
python "$here/adaptive_paired.py"
run_model "$here/lang_effect.py"
python "$here/lang_paired.py"
python "$here/stability.py"
python "$here/smooth.py" cv
