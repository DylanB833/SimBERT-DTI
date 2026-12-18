import pandas as pd
import numpy as np
import os
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw
from IPython.display import display
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import esm

base = Path('/home/bockdaa/drugbank_files')

drugs = pd.read_csv(base / "drugbank_smiles_complete.csv")
drugs['drug_idx'] = drugs.index + 1

output_folder = base / "data" / "mol_images"
output_folder.mkdir(parents=True,exist_ok=True)

def save_mol_image(index,smiles,folder):
	mol = Chem.MolFromSmiles(smiles)
	if mol is None:
		raise ValueError('Invalid SMILES string')

	Chem.rdDepictor.Compute2DCoords(mol)
	img_path = os.path.join(folder, f'Drug_{index}.png')
	Draw.MolToFile(mol, img_path, kekulize=True, size=(256, 256))

for i, row in drugs.iterrows():
	smiles = row['SMILE']
	idx = row['drug_idx']
	save_mol_image(idx, smiles, output_folder)

print(f"Molecule images have been saved.")

proteins = pd.read_csv(base / 'Full_Drugbank.csv')
proteins['prot_idx'] = proteins.index+1

output_folder = base / "data" / "esm_contacts"
os.makedirs(output_folder, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
model = model.to(device)
batch_converter = alphabet.get_batch_converter()
model.eval()

data = [(row['prot_idx'], row['seq']) for i, row in proteins.iterrows()]

batch_size = 1
for i in range(0, len(data), batch_size):
	batch_data = data[i:i + batch_size]
	batch_labels, batch_strs, batch_tokens = batch_converter(batch_data)
	batch_tokens = batch_tokens.to(device)

	with torch.no_grad():
		results = model(batch_tokens, repr_layers=[12], return_contacts=True)
	batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

	for (label, seq), tokens_len, attention_contacts in zip(batch_data, batch_lens, results["contacts"]):
		attention_contacts = attention_contacts[:tokens_len, :tokens_len].cpu()  # Move to CPU for plotting
		fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=200)
		ax.matshow(attention_contacts, cmap='viridis')
		ax.axis('off')
		ax.set_facecolor('black')
		fig.savefig(os.path.join(output_folder, f"Protein_{label}.png"), bbox_inches='tight', transparent=True)
		plt.close(fig)

print(f'Contact maps saved.')
