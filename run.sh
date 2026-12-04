#!/bin/bash

# Begin configuration section.
steps="1-100"
datasets="fiqa squad"
cluster="dtu"

. ./scripts/parse_options.sh

[ -n "$datasets" ] || { echo "$0: no datasets given" >&2; exit 1; }
case $cluster in dtu|taltech) ;; *) echo "$0: unknown cluster $cluster" >&2; exit 1;; esac

steps=$(echo $steps | perl -e '$steps=<STDIN>;  $has_format = 0;
  if($steps =~ m:(\d+)\-$:g){$start = $1; $end = $start + 10; $has_format ++;}
        elsif($steps =~ m:(\d+)\-(\d+):g) { $start = $1; $end = $2; if($start == $end){}elsif($start < $end){ $end = $2 +1;}else{die;} $has_format ++; }  
      if($has_format > 0){$steps=$start;  for($i=$start+1; $i < $end; $i++){$steps .=":$i"; }} print $steps;' 2>/dev/null) || exit 1

if [ ! -z "$steps" ]; then
  for x in $(echo $steps | sed 's/[,:]/ /g'); do
    index=$(printf "%02d" $x)
    declare step$index=1
  done
fi

set -e # exit on error

VENV=.bert-gpu
DATA_DIR=retrieval_data

if [ $cluster = dtu ]; then
  module load python3/3.10.13
fi                                       
unset PYTHONPATH                                  
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1     
mkdir -p logs 
export DATASETS="$datasets"

submit() {
  local out
  if [ $cluster = taltech ]; then
    out=$(sbatch --parsable ${2:+--dependency=afterok:$2 --kill-on-invalid-dep=yes} jobs/$1.sbatch) || return 1
  else
    out=$(bsub ${2:+-w "done($2)"} < jobs/$1.lsf) || return 1
  fi
  local id=$(echo "$out" | grep -o '[0-9]\+' | head -1)
  echo "submitted $1 job $id${2:+ (waits for job $2)}" >&2
  echo $id
}

# Create venv and install the project
if [ ! -z $step01 ]; then
  export PATH=$HOME/.local/bin:$PATH              # where the uv installer puts uv
  if [ ! -d $VENV ]; then
    if command -v uv >/dev/null; then uv venv --seed --python 3.10 $VENV; else python3 -m venv $VENV; fi
  fi
  source $VENV/bin/activate
  python -m pip install -U pip
  python -m pip install -e .
fi

source $VENV/bin/activate                       

# Download and preprocess datasets
if [ ! -z $step02 ]; then
  for ds in $datasets; do
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 \
      python -c "from src.data_utils.corpus import Corpus; Corpus('$ds', '$DATA_DIR')"
  done
fi

# Verify datasets
if [ ! -z $step03 ]; then
  python -m src.data_utils.verify_datasets --data-dir $DATA_DIR $datasets
fi

# Download encoder weights
if [ ! -z $step04 ]; then
  HF_HUB_OFFLINE=0 python -m src.retrievers.models.download_weights
fi

# Fine-tune the DPR encoder per dataset
if [ ! -z $step05 ]; then
  train_job=$(submit train)
fi

# Evaluate TF-IDF, BM25, pretrained and fine-tuned DPR on the test split
if [ ! -z $step06 ]; then
  eval_job=$(submit eval $train_job)
fi

# Plot figures and write the LaTeX results table
if [ ! -z $step07 ]; then
  submit figures $eval_job > /dev/null
fi