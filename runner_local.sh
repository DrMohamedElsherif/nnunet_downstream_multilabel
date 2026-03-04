NNUNET_RAW="/home/r948e/E132-Projekte/Projects/2025_Peretzke_Elsherif_nnTractSeg/Robins_runs/nnunet_raw"
NNUNET_PREPROCESSED="/home/r948e/E132-Projekte/Projects/2025_Peretzke_Elsherif_nnTractSeg/Robins_runs/nnunet_preprocessed"
NNUNET_RESULTS="E132-Projekte/Projects/2025_Peretzke_Elsherif_nnTractSeg/Robins_runs/nnunet_results"

source nnunet_nnssl_env/bin/activate

export nnUNet_raw=$NNUNET_RAW
export nnUNet_preprocessed=$NNUNET_PREPROCESSED
export nnUNet_results=$NNUNET_RESULTS
export nnUNet_compile=0
#nnUNetv2_preprocess_like_nnssl -d 2 -n MAE_openmind_local -pc /home/r948e/E132-Projekte/Projects/2025_Peretzke_DeepDiff/SSL/Results/Dataset005_OpenMindDWI/BaseMAETrainer_BS1__nnsslPlans__onemmiso/fold_all/checkpoint_final.pth -am "like_pretrained"
nnUNetv2_train_pretrained  2  "3d_fullres"  0 -p ptPlans__MAE_openmind_local____Spacing__1.00_1.00_1.00___Norm__Z -tr PretrainedTrainer_DecoderFirst