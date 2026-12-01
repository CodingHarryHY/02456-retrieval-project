#!/bin/bash

# Begin configuration section.
steps="1-100"

. ./scripts/parse_options.sh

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
DATASETS="fiqa squad"

module load $PY_MODULE
#unset PYTHONPATH

# Create venv
if [ ! -z $step01 ]; then
  [ -d $VENV ] || python3 -m venv $VENV
  source $VENV/bin/activate
  python -m pip install -U pip
  python -m pip install -e .
  python -c "import torch, transformers, datasets; \
print('torch', torch.__version__); \
print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
fi

source $VENV/bin/activate 

# Download datasets to HPC
if [ ! -z $step02 ]; then
  for ds in $DATASETS; do
    if [ -d $DATA_DIR/$ds ]; then
      echo "[step02] $DATA_DIR/$ds already exists, skipping"
      continue
    fi
    echo "[step02] downloading $ds to $DATA_DIR/$ds"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0  \
      python -c "from src.data_utils.corpus import Corpus; Corpus('$ds', '$DATA_DIR')"
  done
fi

# Inspect datasets
if [ ! -z $step03 ]; then
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    python -m src.data_utils.verify_datasets --data-dir $DATA_DIR $DATASETS
fi

# Download encoder weights
if [ ! -z $step04 ]; then
  HF_HUB_OFFLINE=0 python -m src.retrievers.models.download_weights
fi