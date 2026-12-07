#!/bin/bash
#SBATCH --job-name=download-hplt3
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=20:00:00

OUTPUT_DIR=/projects/0/hpmlprjs/$USER/datasets
mkdir -p $OUTPUT_DIR
cd $OUTPUT_DIR


# HPLT 2
# wget -O - https://data.hplt-project.org/two/cleaned/nld_Latn_map.txt | wget -x -nH --cut-dirs=2 -i -
# HPLT 3
wget -O - https://data.hplt-project.org/three/sorted/nld_Latn.map | wget -x -nH --cut-dirs=2 -i -
