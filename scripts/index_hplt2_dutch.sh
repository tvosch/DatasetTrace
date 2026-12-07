#!/bin/bash
#SBATCH --job-name=index-array
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=20:00:00
#SBATCH --array=0-11
#SBATCH --output=slurm-%A_%a.out
#SBATCH --constraint=scratch-node

## Prefer scripts/submit_index.sh (plan job + array, output in /projects).
## Save to local disk if possible
## Potentially do more shards and more arrays like NUM_SHARDS=20 and --array=0-19%8
## Aim to have 1 shard max 128 GB?

NUM_SHARDS=20
#apptainer run /scratch-shared/$USER/infini_gram_mini.sif \
#    --data_dir /scratch-shared/$USER/hplt2/dutch/nld_Latn/* \
#    --num_shards 20 \
#    --dry_run
#DATA_DIR=/projects/0/prjs0986/wp12/dataset_delivery/gpt_nl_dataset_v2.1/*
#SAVE_DIR=/scratch-shared/$USER/gpt_nl_dataset_v2.1-sharded/

DATA_DIR=/scratch-shared/$USER/hplt2/dutch/nld_Latn/*
SAVE_DIR=/scratch-shared/$USER/hplt2/dutch/nld_Latn

module load 2024
module load Python/3.12.3-GCCcore-13.3.0
module load GCC/13.3.0
module load MPFR/4.2.1-GCCcore-13.3.0
module load MPC/1.3.1-GCCcore-13.3.0
module load ISL/0.26-GCCcore-13.3.0

echo "Array task ${SLURM_ARRAY_TASK_ID} of ${NUM_SHARDS}"

LOCAL=$TMPDIR/${SLURM_ARRAY_TASK_ID}
mkdir -p $LOCAL
FINAL_DIR=/projects/0/hpmlprjs/$USER/indexes/hplt2-nld/$(printf "%02d" ${SLURM_ARRAY_TASK_ID})

# python -m indexing.indexing \
#     --data_dir   $DATA_DIR \
#     --save_dir   $LOCAL/index \
#     --temp_dir   $LOCAL/tmp \
#     --num_shards $NUM_SHARDS \
#     --shard_id   $SLURM_ARRAY_TASK_ID \
#     --mem 300 \
#     --cpus 64


SIF=/projects/0/hpmlprjs/$USER/containers/infini_gram_mini.sif

DATA_PARENT=$(dirname "${DATA_DIR}")

apptainer exec \
    --bind ${DATA_PARENT}:${DATA_PARENT} \
    --bind ${LOCAL}:${LOCAL} \
    ${SIF} \
    python3 -m indexing.indexing \
    --data_dir ${DATA_DIR} \
    --save_dir ${LOCAL}/index \
    --temp_dir ${LOCAL}/tmp \
    --num_shards $NUM_SHARDS \
    --shard_id   ${SLURM_ARRAY_TASK_ID} \
    --mem 300 \
    --cpus 64


SHARD_ID_PADDED=$(printf "%02d" ${SLURM_ARRAY_TASK_ID})
SRC_DIR=$LOCAL/index/${SHARD_ID_PADDED}
if [ -f "$SRC_DIR/data.fm9" ]; then
    mkdir -p $FINAL_DIR
    # the engine needs both FM-indexes AND both offset tables
    for f in data.fm9 data_offset meta.fm9 meta_offset manifest.json; do
        cp "$SRC_DIR/$f" "$FINAL_DIR/"
    done
else
    echo "Shard ${SLURM_ARRAY_TASK_ID}: no index produced, nothing copied."
fi
