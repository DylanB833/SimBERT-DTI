import pandas as pd
import numpy as np
import gc
import os, sys
import random
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, to_hetero, BatchNorm
from torch.utils.data import Dataset
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, recall_score, confusion_matrix, ndcg_score
from collections import Counter
from torch.cuda.amp import autocast, GradScaler
import torch_geometric.transforms as T

random.seed(42)
torch.manual_seed(42)

def load_dataset(fold):
	base_path = Path("/home/bockdaa/drugbank_files/data")
	smiles = np.load(base_path / "drug_embeddings" / "Drugbank_smiles.npy", allow_pickle=True)
	can_smiles = np.load(base_path / "drug_embeddings" / "Drugbank_canonical_smiles.npy", allow_pickle=True)
	drug_embeds = np.load(base_path / "drug_embeddings" / "Drugbank_molecule_embeddings.npy", allow_pickle=True)
	targets = np.load(base_path / "target_embeddings" / "Drugbank_target_sequences.npy", allow_pickle=True)
	seq_embeds = np.load(base_path / "target_embeddings" / "Drugbank_sequence_embeddings.npy", allow_pickle=True)

	drugs = pd.DataFrame({
		'smiles': smiles,
		'can_smiles': can_smiles,
		'drug_llm_embeddings': drug_embeds.tolist()
		})

	proteins = pd.DataFrame({
		'sequences': targets,
		'protein_llm_embeddings': seq_embeds.tolist()
		})

	protein_indexes = np.load(base_path / "structural_embeddings" / "protein_index.npy")
	protein_embeddings = np.load(base_path / "structural_embeddings" / "protein_contact_embeddings.npy")
	protein_structures = pd.DataFrame({
		"protein_index": protein_indexes,
		"protein_structural_embeddings": list(protein_embeddings)
		})
	drug_indexes = np.load(base_path / "molecule_embeddings" / "mol_names.npy")
	drug_embeddings = np.load(base_path / "molecule_embeddings" / "mol_image_embeddings.npy")
	drug_structures = pd.DataFrame({
		"drug_index": drug_indexes,
		"drug_structural_embeddings": list(drug_embeddings)
		})

	base_path = Path('/home/bockdaa/drugbank_files/setting2')

	dataset_path = base_path / "round0"

	train = pd.read_csv(dataset_path / f"Drugbank{fold}.train.csv")
	valid = pd.read_csv(dataset_path / f"Drugbank{fold}.valid.csv")
	test = pd.read_csv(base_path / "Drugbank.test.csv")

	train['Set'] = "Train"
	valid['Set'] = "Valid"
	test['Set'] = 'Test'

	full_dataset = pd.concat([train, valid, test], ignore_index=True)
	full_dataset.drop(columns=['seq','smiles'],inplace=True)

	proteins['index'] = proteins.index.astype(int) + 1 # Convert to one-based indexing
	protein_structures['protein_index'] = (protein_structures['protein_index'].str.replace("Protein_", '', regex=False).astype(int))

	target_df = pd.merge(proteins, protein_structures, left_on = 'index', right_on='protein_index')
	target_df.drop(columns=['index'],inplace=True)

	drugs['index'] = drugs.index.astype(int)+1
	drug_structures['drug_index'] = (drug_structures['drug_index'].str.replace("Drug_", '', regex=False).astype(int))

	drug_df = pd.merge(drugs, drug_structures, left_on = 'index', right_on='drug_index')
	drug_df.drop(columns=['index'],inplace=True)

	drug_data = pd.merge(full_dataset, drug_df, left_on='drug_idx', right_on='drug_index', how='inner')
	drug_data.drop(columns=['drug_index'],inplace=True)

	target_data = pd.merge(drug_data, target_df, left_on='prot_idx', right_on='protein_index', how='inner')
	target_data.drop(columns=['protein_index'],inplace=True)

	return target_df, drug_df, target_data

class EdgeDataset(Dataset):
	def __init__(self, data: HeteroData, mask: torch.Tensor):
		self.edge_index = data["drug", "interacts_with", "gene"].edge_index[:, mask]
		self.edge_label = data["drug", "interacts_with", "gene"].edge_label[mask]
		self.num_edges = self.edge_index.size(1)

	def __len__(self):
		return self.num_edges

	def __getitem__(self, idx):
		return self.edge_index[:, idx], self.edge_label[idx]

def custom_collate_fn(batch):
	edge_indices = [item[0] for item in batch]  # Extract edge_index from batch
	edge_labels = [item[1] for item in batch]  # Extract edge_label from batch

	# Concatenate edge indices and labels
	edge_index = torch.cat(edge_indices, dim=1)  # Shape: [2, batch_size]
	edge_label = torch.cat(edge_labels, dim=0)   # Shape: [batch_size]

	return edge_index, edge_label

def count_edges(edge_labels):
	counter = Counter(edge_labels.tolist())
	return counter[1.0], counter[0.0]  # Positive, Negative

class FeatureFusion(torch.nn.Module):

	def __init__(self, hidden_channels):
		super().__init__()
		self.fc = torch.nn.Linear(2 * hidden_channels, hidden_channels)

	def forward(self, llm_features, struct_features):
		concat_features = torch.cat([llm_features, struct_features], dim=-1)
		alpha = torch.sigmoid(self.fc(concat_features)) # values are between 0 and 1 because of Sigmoid function
		return alpha * llm_features + (1 - alpha) * struct_features # relative importance of each feature

class Classifier(torch.nn.Module):
	def __init__(self, hidden_channels):
		super().__init__()
		self.fc1 = torch.nn.Linear(2 * hidden_channels, hidden_channels)
		self.fc2 = torch.nn.Linear(hidden_channels, 1)
		self.dropout = torch.nn.Dropout(0.5)

	def forward(self, drug_emb, gene_emb, edge_index):
		if edge_index.shape[0] != 2:
			edge_index = edge_index.t()

		src, dst = edge_index
		drug_emb_src = drug_emb[src]
		gene_emb_dst = gene_emb[dst]

		edge_emb = torch.cat([drug_emb_src, gene_emb_dst], dim=-1)
		edge_emb = F.relu(self.fc1(edge_emb))
		edge_emb = self.dropout(edge_emb)
		return self.fc2(edge_emb).squeeze(-1)

class GNN(torch.nn.Module):
	def __init__(self, hidden_channels):
		super().__init__()
		self.conv1 = SAGEConv(hidden_channels, hidden_channels)
		self.bn1 = BatchNorm(hidden_channels)
		self.dropout = torch.nn.Dropout(0.5)
		self.conv2 = SAGEConv(hidden_channels, hidden_channels)
		self.bn2 = BatchNorm(hidden_channels)


	def forward(self, x, edge_index):
		x = F.relu(self.bn1(self.conv1(x, edge_index)))
		x = self.dropout(x)
		x = F.relu(self.bn2(self.conv2(x, edge_index)))
		return x

class Model(torch.nn.Module):
	def __init__(self, hidden_channels, drug_l_input_size, gene_l_input_size, drug_s_input_size, gene_s_input_size):
		super().__init__()

		# Drug 
		self.drug_llm_lin = torch.nn.Sequential(
			torch.nn.Linear(drug_l_input_size, 512),
			torch.nn.BatchNorm1d(512),
			torch.nn.ReLU(),
			torch.nn.Linear(512, hidden_channels),
			torch.nn.BatchNorm1d(hidden_channels),
			torch.nn.ReLU()
		)
		self.drug_struct_lin = torch.nn.Sequential(
			torch.nn.Linear(drug_s_input_size, 1024),
			torch.nn.BatchNorm1d(1024),
			torch.nn.ReLU(),
			torch.nn.Linear(1024, hidden_channels),
			torch.nn.BatchNorm1d(hidden_channels),
			torch.nn.ReLU()
		)

		# Gene 
		self.gene_llm_lin = torch.nn.Sequential(
			torch.nn.Linear(gene_l_input_size, 1024),
			torch.nn.BatchNorm1d(1024),
			torch.nn.ReLU(),
			torch.nn.Linear(1024, hidden_channels),
			torch.nn.BatchNorm1d(hidden_channels),
			torch.nn.ReLU()
		)
		self.gene_struct_lin = torch.nn.Sequential(
			torch.nn.Linear(gene_s_input_size, 1024),
			torch.nn.BatchNorm1d(1024),
			torch.nn.ReLU(),
			torch.nn.Linear(1024, hidden_channels),
			torch.nn.BatchNorm1d(hidden_channels),
			torch.nn.ReLU()
		)

		self.feature_fusion = FeatureFusion(hidden_channels)
		self.gnn = GNN(hidden_channels)
		self.gnn = to_hetero(self.gnn, metadata=data.metadata())
		self.classifier = Classifier(hidden_channels)

	def forward(self, data, edge_index, edge_label):
		drug_xl = data["drug"].xl.to(device).float()
		drug_xs = data["drug"].xs.to(device).float()
		gene_xl = data["gene"].xl.to(device).float()
		gene_xs = data["gene"].xs.to(device).float()

		# Feature normalization
		drug_xs = (drug_xs - drug_xs.mean(dim=0)) / (drug_xs.std(dim=0, unbiased=False) + 1e-8)
		gene_xs = (gene_xs - gene_xs.mean(dim=0)) / (gene_xs.std(dim=0, unbiased=False) + 1e-8)

		# Feature Fussion
		drug_llm = self.drug_llm_lin(drug_xl)
		drug_struct = self.drug_struct_lin(drug_xs)
		drug_x = self.feature_fusion(drug_llm, drug_struct)

		gene_llm = self.gene_llm_lin(gene_xl)
		gene_struct = self.gene_struct_lin(gene_xs)
		gene_x = self.feature_fusion(gene_llm, gene_struct)

		# Pass through GNN
		x_dict = {"drug": drug_x, "gene": gene_x}
		x_dict = self.gnn(x_dict, data.edge_index_dict)

		drug_emb = x_dict["drug"]
		gene_emb = x_dict["gene"]
		pred = self.classifier(drug_emb, gene_emb, edge_index)

		return pred, edge_label

# Training function

def train_and_validate(model, data, train_loader, val_loader, device, patience=5, max_epochs=100, dataset_name="default",L1=0,L2=0):
	model_save_dir = f"models/{dataset_name}"
	os.makedirs(model_save_dir, exist_ok=True)

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	data.edge_index_dict = {key: edge_index.to(device) for key, edge_index in data.edge_index_dict.items()}
	model = model.to(device)

	# Calculate positive weight for the loss function
	all_labels = torch.cat([labels for _, labels in train_loader], dim=0)
	negative_to_positive_ratio = len(all_labels[all_labels == 0]) / len(all_labels[all_labels == 1])  # Negatives/Positives
	pos_weight=torch.tensor(negative_to_positive_ratio).to(device)

	optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay = 1e-2)
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = 4, eta_min=1e-6)

	best_auroc = 0.0
	best_val_loss = float("inf")
	epochs_no_improve = 0

	num_batches = len(train_loader)
	scaler = GradScaler()

	drug_sims = pd.read_csv("/home/bockdaa/drugbank_files/Full_Drug_similarity", sep=' ', header=None)
	drug_sims.columns = ['D1','D2','S']
	drug_matrix = drug_sims.pivot(index='D1',columns='D2',values='S')
	drug_matrix = torch.tensor(drug_matrix.values, dtype=torch.float32, device=device)

	target_sims = pd.read_csv("/home/bockdaa/drugbank_files/Target_similarity", sep=' ', header=None)
	target_sims.columns = ['T1','T2','S']
	target_matrix = target_sims.pivot(index='T1',columns='T2',values='S')
	target_matrix = torch.tensor(target_matrix.values, dtype=torch.float32,device=device)

	for epoch in range(1, max_epochs + 1):
		print(f"Epoch: {epoch} | ",f"No-improve: {epochs_no_improve}/{patience}")
		print(f"Best AUROC: {best_auroc}")
		model.train()
		total_train_loss, total_train_examples = 0, 0

		for batch_idx, (edge_index, edge_label) in enumerate(train_loader,1):
			if batch_idx % 500 == 0:
				print(f"Batch: {batch_idx}/{num_batches} | {100*(batch_idx/num_batches):.1f}%")

			optimizer.zero_grad()
			edge_index, edge_label = edge_index.to(device), edge_label.to(device)

			with autocast():
				pred, ground_truth = model(data, edge_index, edge_label)

				bce = F.binary_cross_entropy_with_logits(pred, ground_truth, pos_weight=pos_weight)

				batch_drugs = edge_index[:, 0]
				batch_genes = edge_index[:, 1]

				D_batch = drug_matrix[batch_drugs][:,batch_drugs]
				T_batch = target_matrix[batch_genes][:,batch_genes]

				pred_diff = pred[:, None] - pred[None, :]

				drug_reg = (pred_diff.pow(2)*D_batch).mean()
				target_reg = (pred_diff.pow(2)*T_batch).mean()

				loss = bce + L1*drug_reg + L2*target_reg

			scaler.scale(loss).backward()
			scaler.step(optimizer)
			scaler.update()

			total_train_loss += loss.item() * pred.numel()
			total_train_examples += pred.numel()

		avg_train_loss = total_train_loss / total_train_examples

		# Validation
		model.eval()
		total_val_loss, total_val_examples = 0, 0
		preds, ground_truths = [], []

		with torch.no_grad():
			for edge_index, edge_label in val_loader:
				edge_index, edge_label = edge_index.to(device), edge_label.to(device)

				with autocast():
					pred, ground_truth = model(data, edge_index, edge_label)

					bce = F.binary_cross_entropy_with_logits(pred, ground_truth)

					batch_drugs = edge_index[:, 0]
					batch_genes = edge_index[:, 1]

					D_batch = drug_matrix[batch_drugs][:,batch_drugs]
					T_batch = target_matrix[batch_genes][:,batch_genes]

					pred_diff = pred[:, None] - pred[None, :]

					drug_reg = (pred_diff.pow(2)*D_batch).mean()
					target_reg = (pred_diff.pow(2)*T_batch).mean()

					loss = bce + L1*drug_reg + L2*target_reg


				total_val_loss += loss.item() * pred.numel()
				total_val_examples += pred.numel()

				preds.append(pred.cpu())
				ground_truths.append(ground_truth.cpu())

		avg_val_loss = total_val_loss / total_val_examples
		preds = torch.cat(preds, dim=0).sigmoid().numpy()
		ground_truths = torch.cat(ground_truths, dim=0).numpy()

		# Metrics
		auroc = roc_auc_score(ground_truths, preds)

		if auroc > best_auroc:
			best_auroc = auroc
			best_epoch = epoch
			model_save_path = os.path.join(model_save_dir, f"{dataset_name}_2best_model.pt")
			torch.save(model.state_dict(), model_save_path)

		if avg_val_loss < best_val_loss:
			best_val_loss = avg_val_loss
			epochs_no_improve = 0
		else:
			epochs_no_improve += 1

		# Early stopping
		if epochs_no_improve >= patience:
			break

	return best_auroc

def eval_test_set(model, data, data_loader, device):
	model.eval()
	preds, ground_truths = [], []

	with torch.no_grad():
		for edge_index, edge_label in data_loader:
			edge_index, edge_label = edge_index.to(device), edge_label.to(device)
			pred, _ = model(data, edge_index, edge_label)
			preds.append(pred.cpu())
			ground_truths.append(edge_label.cpu())

	preds = torch.cat(preds, dim=0).sigmoid().numpy()
	ground_truths = torch.cat(ground_truths, dim=0).numpy()

	binary_preds = (preds > 0.6).astype(int)

	auroc = roc_auc_score(ground_truths, preds)
	aupr = average_precision_score(ground_truths, preds)
	accuracy = accuracy_score(ground_truths, binary_preds)
	sensitivity = recall_score(ground_truths, binary_preds)
	tn, fp, fn, tp = confusion_matrix(ground_truths, binary_preds).ravel()
	specificity = tn / (tn + fp)


	ndcg = {}
	prec = {}
	recall = {}
	K_list = [10,20,50,100]
	total_positives = max(np.sum(ground_truths),1)

	for K in K_list:
		ndcg[str(K)] = ndcg_score(ground_truths.reshape(1,-1), preds.reshape(1,-1), k=K)

		topK = np.argsort(preds)[::-1][:K]
		relevant = np.sum(ground_truths[topK])

		prec[str(K)] = relevant / K
		recall[str(K)] = relevant / total_positives

	return auroc, aupr, ndcg, prec, recall, accuracy, sensitivity, specificity

hyperparams = [[0.3,30],[1,30],[3,30],[1,20],[1,40]]
num_tests = len(hyperparams)

for fold in range(4,6):
	fold_results = []

	for i, pair in enumerate(hyperparams):
		print(f"\nTesting candidate {i+1} of {num_tests}")
		L1 = pair[0]
		L2 = pair[1]

		genes, drugs, dataset = load_dataset(fold)

		drug_id_map = {}
		gene_id_map = {}

		for i, row in drugs.iterrows():
			drug_id_map[row['drug_index']] = row['smiles']
		for i, row in genes.iterrows():
			gene_id_map[row['protein_index']] = row['sequences']

		drug_llm_embeds = np.array([np.array(emb) for emb in drugs['drug_llm_embeddings']])
		drug_struct_embeds = np.array([np.array(emb) for emb in drugs['drug_structural_embeddings']])
		protein_llm_embeds = np.array([np.array(emb) for emb in genes['protein_llm_embeddings']])
		protein_struct_embeds = np.array([np.array(emb) for emb in genes['protein_structural_embeddings']])

		data = HeteroData()

		data['drug'].node_id = torch.arange(len(drug_id_map))
		data['gene'].node_id = torch.arange(len(gene_id_map))

		data['drug'].xl = torch.tensor(drug_llm_embeds, dtype=torch.float)
		data['drug'].xs = torch.tensor(drug_struct_embeds, dtype=torch.float)
		data['gene'].xl = torch.tensor(protein_llm_embeds, dtype=torch.float)
		data['gene'].xs = torch.tensor(protein_struct_embeds, dtype=torch.float)

		edge_indices, edge_labels, edge_splits = [], [], []

		for _, row in dataset.iterrows():
			drug_idx = row['drug_idx'] - 1 # Convert to zero-based indexing for model
			gene_idx = row['prot_idx'] - 1 # Convert to zero-based indexing for model
			edge_indices.append([drug_idx, gene_idx])
			edge_labels.append(row['interaction'])
			edge_splits.append(row['Set'])

		edge_indices = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
		edge_labels = torch.tensor(edge_labels, dtype=torch.float)

		data['drug','interacts_with','gene'].edge_index = edge_indices
		data['drug','interacts_with', 'gene'].edge_label = edge_labels

		edge_splits = np.array(edge_splits)
		train_mask = torch.tensor(edge_splits == 'Train', dtype=torch.bool)
		valid_mask = torch.tensor(edge_splits == 'Valid', dtype=torch.bool)
		test_mask = torch.tensor(edge_splits == 'Test', dtype=torch.bool)

		data['drug','interacts_with','gene'].train_mask = train_mask
		data['drug','interacts_with','gene'].valid_mask = valid_mask
		data['drug','interacts_with','gene'].test_mask = test_mask

		data = T.ToUndirected()(data)

		train_ds = EdgeDataset(data, train_mask)
		valid_ds = EdgeDataset(data, valid_mask)
		test_ds = EdgeDataset(data, test_mask)

		train_loader = DataLoader(train_ds, batch_size=8192, shuffle=True, collate_fn=custom_collate_fn)
		valid_loader = DataLoader(valid_ds, batch_size=8192, shuffle=False, collate_fn=custom_collate_fn)
		test_loader = DataLoader(test_ds, batch_size=8192, shuffle=False, collate_fn=custom_collate_fn)
		test_loader = valid_loader # REMOVE THIS STEP WHEN YOU WANT TO USE BLIND TESTSET. ONLY USE THIS WHEN WANTING TO KEEP HIDDEN DURING OPTIMIZATION.

		drug_l_input_size=data['drug']['xl'].size(1)
		gene_l_input_size=data['gene']['xl'].size(1)
		drug_s_input_size=data['drug']['xs'].size(1)
		gene_s_input_size=data['gene']['xs'].size(1)

		hidden_channels = 512

		model = Model(hidden_channels, drug_l_input_size, gene_l_input_size, drug_s_input_size, gene_s_input_size)
		device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		gc.collect()
		torch.cuda.empty_cache()
		torch.manual_seed(42)

		#Train the model on the train and validation set
		model = Model(hidden_channels, drug_l_input_size, gene_l_input_size, drug_s_input_size, gene_s_input_size)
		train_and_validate(
			model=model,
			data=data,
			train_loader=train_loader,
			val_loader=valid_loader,
			device=device,
			dataset_name=f"Drugbank_ColdStart_R1F{fold}",
			L1=L1,
			L2=L2
		)


		model_path = f"models/Drugbank_ColdStart_R1F{fold}/Drugbank_ColdStart_R1F{fold}_2best_model.pt"
		model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

		auroc, aupr, ndcg, prec, recall, accuracy, sensitivity, specificity = eval_test_set(model, data, test_loader, device)

		fold_results.append({
			"L1": L1,
			"L2": L2,
			"AUROC": auroc,
			"AUPR": aupr,
			"Accuracy": accuracy,
			"Sensitivity": sensitivity,
			"Specificity": specificity,
			"NDCG@10": ndcg['10'],
			"NDCG@20": ndcg['20'],
			"NDCG@50": ndcg['50'],
			"NDCG@100": ndcg['100'],
			"PREC@10": prec['10'],
			"PREC@20": prec['20'],
			"PREC@50": prec['50'],
			"PREC@100": prec['100'],
			"RECALL@10": recall['10'],
			"RECALL@20": recall['20'],
			"RECALL@50": recall['50'],
			"RECALL@100": recall['100']
			}
		)

		result_df = pd.DataFrame(fold_results)
		result_df.to_csv(f"/home/bockdaa/data/DTIModels/Top_DTI/model_results/Round1_F{fold}.csv",index=False)
