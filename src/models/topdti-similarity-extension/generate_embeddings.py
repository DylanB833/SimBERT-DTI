'''
import os
import pandas as pd
import numpy as np
from pathlib import Path
import re
import torch
from transformers import T5Tokenizer, T5EncoderModel
from tqdm import tqdm

class ProteinEmbeddingsExtractor:
    def __init__(self, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model_name = "Rostlab/prot_t5_xl_half_uniref50-enc"
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name, do_lower_case=False, legacy=True)
        self.model = T5EncoderModel.from_pretrained(self.model_name).to(self.device).eval()

    #generates embeddings for protein sequences
    def get_embeddings(self, seq):
        sequence_examples = [" ".join(list(re.sub(r"[UZOB]", "X", seq)))]
        ids = self.tokenizer(sequence_examples, add_special_tokens=True,padding='longest')
        input_ids = torch.tensor(ids['input_ids']).to(self.device)
        attention_mask = torch.tensor(ids['attention_mask']).to(self.device)

        with torch.no_grad():
            embedding_repr = self.model(input_ids=input_ids, attention_mask=attention_mask)

        emb_0 = embedding_repr.last_hidden_state[0]
        return emb_0.mean(dim=0).detach().cpu().numpy()

    def process_and_save(self, data, output_dir, dataset_name):

        sequences = data['seq']

        sequence_embeddings = []
        for seq in tqdm(sequences, desc=f"Processing sequences in {dataset_name}"):
            embedding = self.get_embeddings(seq)
            sequence_embeddings.append(embedding)

        print(len(sequence_embeddings))
        embeddings_array = np.array(sequence_embeddings)
        np.save(output_dir / f"{dataset_name}_target_sequences.npy", sequences)
        np.save(output_dir / f"{dataset_name}_sequence_embeddings.npy", embeddings_array)

base_dir = Path('/home/bockdaa/drugbank_files')

protein_extractor = ProteinEmbeddingsExtractor()

protein_dataset = base_dir / "Full_Drugbank.csv"
data = pd.read_csv(protein_dataset)

out_dir = base_dir / 'data' / 'target_embeddings'
out_dir.mkdir(parents=True, exist_ok=True)

protein_extractor.process_and_save(data, out_dir, dataset_name='Drugbank')
seq_names = np.load(base_dir / 'data' / 'target_embeddings' / 'Drugbank_target_sequences.npy', allow_pickle=True)
embeds = np.load(base_dir / 'data' / 'target_embeddings' / 'Drugbank_sequence_embeddings.npy', allow_pickle=True)
df = pd.DataFrame({'sequences': seq_names, 'protein_llm_embeddings': embeds.tolist()}, index=pd.RangeIndex(1, len(data)+1))
df.head()
df.to_csv("/home/bockdaa/drugbank_files/data/target_embeddings/Drugbank_target_embeddings.csv",index=True)

'''

import os
from pathlib import Path
os.chdir("/home/bockdaa/data/DTIModels/Top_DTI/model/molformer")


from argparse import Namespace
import yaml, torch
import numpy as np
import pandas as pd
from fast_transformers.masking import LengthMask as LM
from tokenizer.tokenizer import MolTranBertTokenizer
from train_pubchem_light import LightningModule
from rdkit import Chem
from tqdm import tqdm

import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

class MoleculeEmbeddingsExtractor:
	def __init__(self, model_path, checkpoint_path):

		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
		print(f"Loading MolFormer model from: {model_path}")

		# Load configuration
		with open(Path(model_path) / 'data/Pretrained MoLFormer/hparams.yaml', 'r') as f:
			self.config = Namespace(**yaml.safe_load(f))

		# Load tokenizer and model
		self.tokenizer = MolTranBertTokenizer(Path(model_path) / 'bert_vocab.txt')

		self.model = LightningModule(self.config, self.tokenizer.vocab).load_from_checkpoint(
		Path(checkpoint_path), config=self.config, vocab=self.tokenizer.vocab
		).to(self.device).eval()


	def batch_split(self, data, batch_size=64):
		for i in range(0, len(data), batch_size):
			yield data[i:i + batch_size]

	def embed(self, smiles, batch_size=64):
		"""
		Embed SMILES strings into molecule embeddings.
		"""
		self.model.eval()
		embeddings = []
		for batch in self.batch_split(smiles, batch_size=batch_size):
			batch_enc = self.tokenizer.batch_encode_plus(batch, padding='longest', add_special_tokens=True)
			idx = torch.tensor(batch_enc['input_ids']).to(self.device)
			mask = torch.tensor(batch_enc['attention_mask']).to(self.device)
			with torch.no_grad():
				token_embeddings = self.model.blocks(self.model.tok_emb(idx), length_mask=LM(mask.sum(-1)))

			# Average pooling over tokens
			input_mask_expanded = mask.unsqueeze(-1).expand(token_embeddings.size()).float()
			sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
			sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
			embedding = sum_embeddings / sum_mask
			embeddings.append(embedding.cpu())
		return torch.cat(embeddings)

	def canonicalize(self, s):
	# Ensure s is not None and is a valid SMILES string
		if s is not None and Chem.MolFromSmiles(s):
			return Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False)
		else:
			return None  # Return None if the SMILES string is invalid or None

	def process_and_save(self, data, output_dir, dataset_name):
		smiles = data['SMILE']

		canonicalized_smiles = []
		for s in tqdm(smiles, desc=f"Processing sequences in {dataset_name}"):
			canonicalized_smiles.append(self.canonicalize(s))

		embeddings = self.embed(canonicalized_smiles).numpy()

		np.save(output_dir / f"{dataset_name}_smiles.npy", smiles)
		np.save(output_dir / f"{dataset_name}_canonical_smiles.npy", canonicalized_smiles)
		np.save(output_dir / f"{dataset_name}_molecule_embeddings.npy", embeddings)

lib_path = Path("/home/bockdaa/data/DTIModels/Top_DTI/model/molformer")
checkpoint_path = lib_path / "data/Pretrained MoLFormer/checkpoints/N-Step-Checkpoint_3_30000.ckpt"


molecule_extractor = MoleculeEmbeddingsExtractor(
	model_path=lib_path,
	checkpoint_path=checkpoint_path
)

drug_dataset = Path("/home/bockdaa/drugbank_files/drugbank_smiles_complete.csv")
data = pd.read_csv(drug_dataset)

out_dir = Path("/home/bockdaa/drugbank_files") / 'data' / 'drug_embeddings'
out_dir.mkdir(parents=True, exist_ok=True)

molecule_extractor.process_and_save(data, out_dir, dataset_name='Drugbank')
base_dir = Path("/home/bockdaa/drugbank_files")
drug_names = np.load(base_dir / 'data' / 'drug_embeddings' / 'Drugbank_smiles.npy', allow_pickle=True)
canon_drug_names = np.load(base_dir / 'data' / 'drug_embeddings' / 'Drugbank_canonical_smiles.npy', allow_pickle=True)
drug_embeds = np.load(base_dir / 'data' / 'drug_embeddings' / 'Drugbank_molecule_embeddings.npy', allow_pickle=True)

df = pd.DataFrame({'smiles': drug_names, "can_smiles": canon_drug_names,'drug_llm_embeddings': drug_embeds.tolist()})
df.head()
df.to_csv("/home/bockdaa/drugbank_files/data/drug_embeddings/Drugbank_drug_embeddings.csv",index=True)

