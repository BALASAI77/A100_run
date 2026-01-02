#!/bin/bash
#SBATCH --job-name=mamba_train
#SBATCH --output=training_%j.out
#SBATCH --error=training_%j.err
#SBATCH --account=lfovia
#SBATCH --qos=lfovia_qos
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# Activate Environment
source ~/.bashrc
module load cuda/12.1 # Load CUDA if needed
conda activate mamba_a100

echo "Starting training on $(hostname)"
nvidia-smi

# Check for dataset and extract if needed
DATASET_CSV="Clustered_100k_dataset.csv"

if [ ! -f "$DATASET_CSV" ]; then
    echo "Dataset CSV not found. Looking for .tar.gz archive..."
    # Find any tar.gz file
    TAR_FILE=$(ls *.tar.gz 2>/dev/null | head -n 1)
    
    if [ ! -z "$TAR_FILE" ]; then
        echo "Found archive: $TAR_FILE. Extracting..."
        python prepare_large_dataset.py --csv_file "$TAR_FILE"
        
        # Assume extraction creates the CSV or update DATASET_CSV var if different
        # prepare_large_dataset.py extracts relative to current dir
    else
        echo "Error: No .csv or .tar.gz dataset found!"
        exit 1
    fi
fi

# Run Training
# Adjustable parameters
python train.py \
    --data_path "$DATASET_CSV" \
    --epochs 50 \
    --output_dir mamba_rna_checkpoints_a100 \
    --batch_size 16 \
    --gradient_accumulation_steps 1

echo "Training complete."
