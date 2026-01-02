# A100 Cluster Execution Guide for Mamba RNA

This folder contains everything needed to train the Mamba RNA model on an A100 GPU cluster.

## 1. Setup

### 1. Setup

### A. Clone & Transfer
Assuming this folder is part of your repo:
```bash
git clone <your-repo-url>
cd Mamba_RNA/A100_run
```

**Dataset Transfer**:
Simply upload your `.tar.gz` dataset file to this folder.
```bash
scp your_dataset.tar.gz user@103.42.201.29:~/Mamba_RNA/A100_run/
```
*Note: The training script (`run_train.slurm`) will automatically detect and extract any `.tar.gz` file if the CSV is missing.*


### B. Environment Installation
The most critical step is installing `mamba_ssm` correctly to use the A100's capabilities.

```bash
# 1. Create Environment
conda create -n mamba_a100 python=3.10 -y
conda activate mamba_a100

# 2. Install PyTorch with CUDA 12.1 (Compatible with most A100 setups)
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# 3. Install Mamba optimized kernels
# This requires nvcc to be available. If not, load the module (e.g., module load cuda/12.1)
pip install mamba-ssm causal-conv1d

# 4. Install other dependencies
pip install -r requirements.txt
```

> **Note**: If `pip install mamba-ssm` fails, ensure you have the CUDA compiler (`nvcc`) in your path matching your PyTorch CUDA version.

## 2. Data Preparation

You will need your dataset (e.g., `Clustered_100k_dataset.csv` or similar).

If you have a tar.gz file:
```bash
python prepare_large_dataset.py --csv_file your_dataset.tar.gz
```

Or simply place your `.csv` file in this folder.

## 3. Running Training

### Optimized Command (A100)
Since A100 has 40GB or 80GB VRAM, we can use a larger batch size.

```bash
python train.py \
    --data_path Clustered_100k_dataset.csv \
    --epochs 50 \
    --output_dir checkpoints_a100 \
    --batch_size 32 \
    --gradient_accumulation_steps 1
```

### SLURM Submission (Cluster Specifics)
Based on `A100_usage.pdf`, this cluster requires specific account and QoS settings.

**Correct SLURM Flags:**
```bash
#SBATCH --account=lfovia
#SBATCH --qos=lfovia_qos
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
```

I have updated `run_train.slurm` in this folder to include these automatically.
To submit:
```bash
sbatch run_train.slurm
```

### Interactive Session
If you want to debug interactively, use:
```bash
srun --account=lfovia --qos=lfovia_qos --partition=gpu-a100 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G --pty bash
```

## 4. Troubleshooting
- **Mamba not installed**: The code will fallback to `mamba_minimal.py` (Pure PyTorch). It works but is slow. Check the logs at the start of training to see if "Mamba-ssm not found" appears.
- **OOM Errors**: If you run out of memory, reduce `--batch_size` (e.g., to 16 or 8) and increase `--gradient_accumulation_steps` to compensate.
