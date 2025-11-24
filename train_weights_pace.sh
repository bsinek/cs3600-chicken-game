#!/bin/bash
#SBATCH --job-name=train_bryce_weights
#SBATCH -N1 --ntasks-per-node=1
#SBATCH --mem=8GB
#SBATCH --time=06:00:00
#SBATCH -o training-%j.out
#SBATCH -e training-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL

# Load Python module
module load python/3.10

# Create or activate virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3.10 -m venv venv
    source venv/bin/activate
    echo "Installing dependencies..."
    pip install -r requirements.txt
else
    echo "Using existing virtual environment..."
    source venv/bin/activate
fi

# Run training
python -u "3600-agents/Bryce Leng Huff/train_weights.py" --games 4 --maxiter 3 --popsize 2

# Deactivate venv
deactivate
