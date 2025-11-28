# Animals Classifier


Simple CNN training project for an animals image dataset (organized as subfolders per class).


## How to use
1. Place your dataset in `data/Animals` with subfolders per class (e.g. `data/Animals/cat`, `data/Animals/dog`).
2. Create a virtual environment and install requirements:


```bash
python -m venv venv
source venv/bin/activate # or venv\Scripts\activate on Windows
pip install -r requirements.txt

Train:
rc/train.py --data_dir ./data/Animals --epochs 50 --batch_size 32 --img_size 128

Visualize predictions:
th ./models/best_model.h5 --data_dir ./data/Animals --img_size 128 --n_samples 5
