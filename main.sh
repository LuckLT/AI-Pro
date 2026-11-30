# cd root
#conda activate Prostate
cd /home/litaozhao/Code_tobiopsy/   # Please change to your code path
python dicom2niih5_for_stanford.py

# organ segmentation
cd segmentation/organ_segmentation
python test_self.py

# prostate roi
cd ../..
python prostate_roi.py

# Histogram Matching
python histogram_matching.py

# lesion segmentation/
# branch1
cd code_nnUNet
# T2   Please change to your data path
CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict_prostate_triple_class_t2 -i /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/nnUNet_input -o /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/seg_branch1_T2 -d 536 -c 2d -f all --save_probabilities -tr "nnUNetTrainer_triple_class" -chk "checkpoint_final_FocalLoss_weight_cp.pth"
# ADC   Please change to your data path
CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict_prostate_triple_class_adc -i /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/nnUNet_input -o /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/seg_branch1_ADC -d 536 -c 2d -f all --save_probabilities -tr "nnUNetTrainer_triple_class" -chk "checkpoint_final_FocalLoss_weight_cp.pth"
# DWI    Please change to your data path
CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict_prostate_triple_class_dwi -i /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/nnUNet_input -o /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/seg_branch1_DWI -d 536 -c 2d -f all --save_probabilities -tr "nnUNetTrainer_triple_class" -chk "checkpoint_final_FocalLoss_weight_cp.pth"
### branch2   Please change to your data path
CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict_prostate_one_class -i /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/nnUNet_input -o /home/litaozhao/Code_tobiopsy/data/lesion_segmentation/seg_branch2 -d 537 -c 2d -f all --save_probabilities -tr "nnUNetTrainer_one_class" -chk "checkpoint_best_cp.pth"
cd ../
python get_prob.py

# fusion imagesy_zlt
python concat_img.py
python seg_generated_class.py
python segmantation_results.py

# classification
cd classification
python roi_test.py

python MyTest_t2_nohist_multilesion_T2.py   # T2 lesion_level
python MyTest_t2_nohist_multilesion_ADC.py   # ADC lesion_level
python MyTest_t2_nohist_multilesion_DWI.py   # DWI lesion_level
python MyTest_t2_nohist_T2.py   # T2 patient_level
python MyTest_t2_nohist_ADC.py   # ADC patient_level
python MyTest_t2_nohist_DWI.py   # DWI patient_level
python fusion_lesion_patient_final.py   # fusion
python results_final.py
python lesion_level_csPCa.py

