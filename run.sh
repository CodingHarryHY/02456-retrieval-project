#!/bin/bash

# Begin configuration section.
steps="1-100"
datasets="fiqa squad"

. ./scripts/parse_options.sh

[ -n "$datasets" ] || { echo "$0: no datasets given" >&2; exit 1; }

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
PY_MODULE=python3/3.10.13
DATA_DIR=retrieval_data

module load $PY_MODULE
unset PYTHONPATH                                  
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1     
mkdir -p logs                                     

# Create venv and install the project
if [ ! -z $step01 ]; then
  [ -d $VENV ] || python3 -m venv $VENV
  source $VENV/bin/activate
  python -m pip install -U pip
  python -m pip install -e .
fi

source $VENV/bin/activate                         # LSF jobs below inherit this environment

# Download and preprocess datasets -> $DATA_DIR/<dataset>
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
  bsub <<EOF
#BSUB -J dpr_train
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 06:00
#BSUB -o logs/train_%J.out
#BSUB -e logs/train_%J.err
set -e
for ds in $datasets; do python -m src.training.train dataset=\$ds; done
EOF
fi