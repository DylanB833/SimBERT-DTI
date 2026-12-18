import os
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
from gtda.homology import CubicalPersistence
from gtda.diagrams import BettiCurve, PersistenceLandscape
from tqdm import tqdm
'''
base_dir = Path('/home/bockdaa/drugbank_files/data')
folder_path = base_dir / "mol_images"

cubical_persistence = CubicalPersistence(n_jobs=-1)
BC = BettiCurve(n_bins=50, n_jobs=-1)
PL = PersistenceLandscape(n_bins=100, n_jobs=-1)


data = []

for filename in tqdm(os.listdir(folder_path), desc="Processing images"):
	if filename.endswith(".png"):
		image_path = os.path.join(folder_path, filename)


		drug_name = os.path.splitext(filename)[0]


		image = Image.open(image_path)
		channels = {
		    "gray": np.array(image.convert("L"))[None, :, :],
		    "red": np.array(image)[:, :, 0][None, :, :],
		    "green": np.array(image)[:, :, 1][None, :, :],
		    "blue": np.array(image)[:, :, 2][None, :, :]
		}


		all_features = {}

		for channel_name, channel_data in channels.items():
			persistence_diagrams = cubical_persistence.fit_transform(channel_data)

			# BettiCurve 
			bc_features = BC.fit_transform(persistence_diagrams)
			bc_features_flatten = np.reshape(bc_features, -1)

			# PersistenceLandscape 
			pl_features = PL.fit_transform(persistence_diagrams)
			pl_features_flatten = np.reshape(pl_features, -1)


			combined_features = np.concatenate([bc_features_flatten, pl_features_flatten])
			all_features[channel_name] = combined_features


		final_features = np.concatenate([
			all_features["gray"],
			all_features["red"],
			all_features["green"],
			all_features["blue"]
		])
		data.append({'drug_name': drug_name, 'structural_embedding': final_features})

embeddings_df = pd.DataFrame(data)

outdir = base_dir / 'molecule_embeddings'
outdir.mkdir(parents=True, exist_ok=True)

embeddings = np.array(embeddings_df['structural_embedding'].tolist())
drug_names = np.array(embeddings_df['drug_name'].tolist(),dtype=str)

np.save(os.path.join(outdir, 'mol_image_embeddings.npy'), embeddings)
np.save(os.path.join(outdir, 'mol_names.npy'), drug_names)

print("Saved embeddings and drug names successfully.")
'''

base_dir = Path('/home/bockdaa/drugbank_files/data')
folder_path = base_dir / "esm_contacts"


cubical_persistence = CubicalPersistence(n_jobs=-1)
BC = BettiCurve(n_bins=50, n_jobs=-1)
PL = PersistenceLandscape(n_bins=100, n_jobs=-1)


contact_data = []


for filename in tqdm(os.listdir(folder_path), desc="Processing images"):
	if filename.endswith(".png"):
		image_path = os.path.join(folder_path, filename)


		drug_name = os.path.splitext(filename)[0]


		image = Image.open(image_path)
		channels = {
			"gray": np.array(image.convert("L"))[None, :, :],
			"red": np.array(image)[:, :, 0][None, :, :],
			"green": np.array(image)[:, :, 1][None, :, :],
			"blue": np.array(image)[:, :, 2][None, :, :]
		}


		all_features = {}

		for channel_name, channel_data in channels.items():
			persistence_diagrams = cubical_persistence.fit_transform(channel_data)

			# BettiCurve
			bc_features = BC.fit_transform(persistence_diagrams)
			bc_features_flatten = np.reshape(bc_features, -1)

			# PersistenceLandscape
			pl_features = PL.fit_transform(persistence_diagrams)
			pl_features_flatten = np.reshape(pl_features, -1)


			combined_features = np.concatenate([bc_features_flatten, pl_features_flatten])
			all_features[channel_name] = combined_features


		final_features = np.concatenate([
			all_features["gray"],
			all_features["red"],
			all_features["green"],
			all_features["blue"]
		])

		contact_data.append({"protein_index": drug_name, "protein_structural_embedding": final_features})

contact_embeddings_df = pd.DataFrame(contact_data)

outdir = base_dir / "structural_embeddings"
outdir.mkdir(parents=True, exist_ok=True)

contact_embeddings = np.array(contact_embeddings_df['protein_structural_embedding'].tolist())
protein_names = np.array(contact_embeddings_df['protein_index'].tolist(), dtype=str)

np.save(os.path.join(outdir, "protein_contact_embeddings.npy"), contact_embeddings)
np.save(os.path.join(outdir, "protein_index.npy"), protein_names)

print("Saved embeddings and protein names successfully.")
