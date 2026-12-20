import pandas as pd
from utils import *
from DL_ClassifierModel import *
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

matrix_path = "PATH TO INTERACTION MATRIX"
setting = "PATH TO SETTING'S DIRECTORY"

model_name = "S1_BridgeDTI"

rounds = [(1,1),(1,2),(1,3),(1,4),(1,5),(2,1),(2,2),(2,3),(2,4),(2,5),(3,1),(3,2),(3,3),(3,4),(3,5)]
hyperparams = ["LIST OF OPTIONS"] # List of hyperparameter pairs you wish to try. (1,1) is optimal and (0,0) is baseline. 

for r in rounds:
	round_num = r[0]
	fold = r[1]
	round_dir = setting + f"/round{round_num}"
	test_path = round_dir + "/DATASETNAME.test.csv"
	Y_indices = pd.read_csv(test_path)['row_idx'].tolist()
	fold_dir = round_dir + f"/fold{fold}"
	train_path = fold_dir + "/DATASETNAME.train.csv"
	X_indices = pd.read_csv(train_path)['row_idx'].tolist()
	valid_path = fold_dir + "/DATASETNAME.valid.csv"
	V_indices = pd.read_csv(valid_path)['row_idx'].tolist()

	for option in hyperparams:
		L1 = option[0]
		L2 = option[1]
		print(f"Round{round_num} Fold{fold}: L1={L1}, L2={L2}")

		dataClass = DataClass_normal(dataPath=matrix_path,sep=',',Yids=Y_indices,Xids=X_indices,Vids=V_indices)
		model = DTI_Bridge(outSize=128,
			cHiddenSizeList=[1024],
			fHiddenSizeList=[1024,256],
			fSize=1024, cSize=dataClass.pContFeat.shape[1],
			gcnHiddenSizeList=[128,128], fcHiddenSizeList=[128], nodeNum=64,
			hdnDropout=0.5, fcDropout=0.5, device=torch.device('cuda'),L1=L1,L2=L2)

		model.train(dataClass, trainSize=4096, batchSize=4096, epoch=128,
			stopRounds=-1, earlyStop=30,
			savePath=f'{model_name}_R{round_num}F{fold}L1{L1}L2{L2}',
			preheat=0, metrics='AUPR')
