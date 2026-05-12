NNUNET_RAW="/home/r948e/E132-Projekte/Projects/2025_Peretzke_Elsherif_nnTractSeg/Robins_runs/nnunet_raw"
NNUNET_PREPROCESSED="/home/r948e/E132-Projekte/Projects/2025_Peretzke_Elsherif_nnTractSeg/Robins_runs/nnunet_preprocessed"
NNUNET_RESULTS="E132-Projekte/Projects/2025_Peretzke_Elsherif_nnTractSeg/Robins_runs/nnunet_results"

source nnunet_nnssl_env/bin/activate

export nnUNet_raw=$NNUNET_RAW
export nnUNet_preprocessed=$NNUNET_PREPROCESSED
export nnUNet_results=$NNUNET_RESULTS
export nnUNet_compile=0
#nnUNetv2_preprocess_like_nnssl -d 2 -n MAE_openmind -pc /home/r948e/E132-Projekte/Projects/2025_Peretzke_DeepDiff/SSL/Results/Dataset005_OpenMindDWI/BaseMAETrainer_BS1__nnsslPlans__onemmiso/fold_all/checkpoint_final.pth -am "like_pretrained"hist

bsub -gpu num=1:j_exclusive=yes:gmem=5G -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_adaption && nnUNetv2_plan_and_preprocess -d 41 --no_pp"

bsub -gpu num=1:j_exclusive=yes:gmem=5G -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_plan_and_preprocess -d 50 --peaks --multilabel --no_pp"
bsub -gpu num=1:j_exclusive=yes:gmem=5G -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_preprocess_like_nnssl -d 41 -n MAE_openmind -pc /dkfz/cluster/gpu/checkpoints/OE0441/t006d/nnssl_hugging_face/ResEncL_OpenMind_MAE/checkpoint_final.pth -am "default_nnunet""
bsub -gpu num=1:j_exclusive=yes:gmem=5G -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_preprocess_like_nnssl -d 50 -n BaseMAETrainerPeaks_BS1_BlockyAug_D017 -pc /omics/groups/OE0441/E132-Projekte/Projects/2025_Peretzke_DeepDiff/SSL/Results/Dataset017_OpenMindDWI/BaseMAETrainerPeaks_BS1_BlockyAug__nnsslPlans__noresample/fold_all/checkpoint_final.pth -am "default_nnunet" --peaks"
bsub -gpu num=1:j_exclusive=yes:gmem=5G -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_adaption && nnUNetv2_preprocess_like_nnssl -d 41 -n MAE_openmind -pc /dkfz/cluster/gpu/checkpoints/OE0441/t006d/nnssl_hugging_face/ResEncL_OpenMind_MAE/checkpoint_final.pth -am "default_nnunet""

bsub -gpu num=1:j_exclusive=yes:gmem=5G -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_preprocess_like_nnssl -d 41 -n MAE_openmind_DWI -pc /omics/groups/OE0441/E132-Projekte/Projects/2025_Peretzke_DeepDiff/SSL/Results/Dataset005_OpenMindDWI/BaseMAETrainer_BS1__nnsslPlans__onemmiso/fold_all/checkpoint_final.pth -am "default_nnunet""
bsub -gpu num=1:j_exclusive=yes:gmem=5G -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_preprocess_like_nnssl -d 41 -n MAE_openmind_DWI -pc /omics/groups/OE0441/E132-Projekte/Projects/2025_Peretzke_DeepDiff/SSL/Results/Dataset005_OpenMindDWI/BaseMAETrainer_BS1__nnsslPlans__onemmiso/fold_all/checkpoint_final.pth -am "like_pretrained""

bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  0 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  1 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  2 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  3 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"

bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  0 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  1 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  2 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  3 -p ptPlans__MAE_openmind_DWI____Spacing__1.00_1.00_1.00___Norm__Z"

bsub -gpu "num=1:j_exclusive=yes:gmem=10G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"
bsub -gpu num=1:j_exclusive=yes:gmem=20 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  1 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"
bsub -gpu num=1:j_exclusive=yes:gmem=20 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  2 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"
bsub -gpu num=1:j_exclusive=yes:gmem=20 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  3 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z --from_scratch"

bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  0 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  1 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  2 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z"
bsub -gpu num=1:j_exclusive=yes:gmem=10 -R "select[hname!='e071-gpu07'] rusage[mem=70G]" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  40  3d_fullres  3 -p ptPlans__MAE_openmind____Spacing__1.00_1.00_1.00___Norm__Z"


bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  0 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch"
bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch"
bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  2 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch"
bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  3 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch"

bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  0 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z"
bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z"
bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  2 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z"
bsub -gpu "num=1:j_exclusive=yes:gmem=15G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && nnUNetv2_train_pretrained  41  3d_fullres  3 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z"

#bsub -gpu "num=1:j_exclusive=yes:gmem=20" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  0 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"
#bsub -gpu "num=1:j_exclusive=yes:gmem=20" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"
#bsub -gpu "num=1:j_exclusive=yes:gmem=20" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  2 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"
#bsub -gpu "num=1:j_exclusive=yes:gmem=20" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  3 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"

#bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  0 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  2 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  3 -p ptPlans__MAE_openmind____Spacing__1.25_1.25_1.25___Norm__Z --c"

bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  0 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  2 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  3 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --from_scratch --c"

bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=20 && nnUNetv2_train_pretrained  41  3d_fullres  0 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=20 && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=20 && nnUNetv2_train_pretrained  41  3d_fullres  2 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=20 && nnUNetv2_train_pretrained  41  3d_fullres  3 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"

bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained  41  3d_fullres  0 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=20 && nnUNetv2_train_pretrained  41  3d_fullres  1 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=20 && nnUNetv2_train_pretrained  41  3d_fullres  2 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=20 && nnUNetv2_train_pretrained  41  3d_fullres  3 -p ptPlans__MAE_openmind_DWI____Spacing__1.25_1.25_1.25___Norm__Z --c"

bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 0 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks --from_scratch"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 1 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks --from_scratch"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 2 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks --from_scratch"
bsub -gpu "num=1:j_exclusive=yes:gmem=20G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 3 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks --from_scratch"


bsub -gpu "num=1:j_exclusive=yes:gmem=17G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 0 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks"
bsub -gpu "num=1:j_exclusive=yes:gmem=17G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 1 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks"
bsub -gpu "num=1:j_exclusive=yes:gmem=17G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 2 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks"
bsub -gpu "num=1:j_exclusive=yes:gmem=17G" -R "select[hname!='e071-gpu07']" -L /bin/bash -q gpu-pro "source ~/.bashrc_nnunet_downstream && export nnUNet_n_proc_DA=5 && nnUNetv2_train_pretrained 50 3d_fullres 3 -p ptPlans__BaseMAETrainerPeaks_BS1_BlockyAug_D017____Spacing__None_None_None___Norm__NoNorm --peaks"


