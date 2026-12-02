#!/bin/bash
#SBATCH -J ddpo_vc_whisper_adress_fhs_gold92
#SBATCH -o logs/%j_ddpo_vc_whisper_adress_fhs_gold92.out
#SBATCH -e logs/%j_ddpo_vc_whisper_adress_fhs_gold92.err
##SBATCH --qos=priority
#SBATCH --qos=regular
#SBATCH --gres=gpu:2
##SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --partition=a6
##SBATCH --partition=a5
##SBATCH --partition=2080
#SBATCH --exclude=sls-a5-3

export HOME=/data/sls/scratch/limingw
export CONDA_ROOT=/data/sls/scratch/limingw/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate knnvc_whisper 
tgt_dir=/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/data
target_speakers=0-4437,1-0003,1-0755,1-1417,1-2385
dpo_target_speakers=S001,S003,S079,S087
cd ..
style_reward_weight=0.0
pretrain_loss_weight=0.0

exp_dir=$PWD/exp/ddpo_vc_adress_fhs_gold92_wavlm_L18_whisper_synthetic_stylerewardweight${style_reward_weight}_pretrainlossweight${pretrain_loss_weight}_v2
#exp_dir=$PWD/exp/ddpo_vc_adress_fhs_gold92_wavlm_L18_whisper-trained-on-adress_synthetic_stylerewardweight${style_reward_weight}_pretrainlossweight${pretrain_loss_weight}
if [ ! -d $exp_dir ]; then
    mkdir -p $exp_dir
fi
echo $exp_dir

init_model_dir=$PWD/exp/ddpo_vc_fhs_wavlm_L18
#init_classifier_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_whisper_v2
ln -sf $init_model_dir/vc.pt $exp_dir/vc.pt
#ln -s $init_classifier_dir/dementia_classifier_last.pt $exp_dir/dementia_classifier.pt
stage=40
stop_stage=40
if [ $stage -le 30 ] && [ $stop_stage -ge 30 ]; then
    rm $exp_dir/*.{png,wav}
    python train_dec_adress_fhs_gold92_ddpo_whisper_synthetic.py \
        --manifest_dir $tgt_dir \
        --vc_manifest_dir $tgt_dir \
        --hifigan_dir $PWD/vocoder \
        --target_speakers $target_speakers \
    	--dpo_target_speakers $dpo_target_speakers \
        --exp_dir $exp_dir \
        --start_step 0 \
        --batch_size 1 \
    	--accumulation_steps 16 \
    	--style_reward_weight $style_reward_weight \
    	--pretrain_loss_weight $pretrain_loss_weight \
        --ddpo_lr 2e-6 \
        --ddpo_steps 8000
fi

if [ $stage -le 31 ] && [ $stop_stage -ge 31 ]; then
    python train_whisper_classifier_adress_fhs.py \
        --manifest_dir $tgt_dir \
        --exp_dir $exp_dir \
        --batch_size 1
fi

if [ $stage -le 40 ] && [ $stop_stage -ge 40 ]; then
    #classifier_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_50diffsteps_advclip
    #classifier_dir=/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/ddpo_vc/exp/ddpo_vc_adress_wavlm_L18_whisper_v2
    classifier_dir=/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/ddpo_vc/exp/ddpo_vc_adress_fhs_gold92_wavlm_L18_whisper_synthetic_stylerewardweight0.0_pretrainlossweight0.0_v2
    #classifier_type=efficientnet
    classifier_type=whisper
    #for step in 2000 3000 4000 0; do
    #for step in 1000; do
    for step in 0; do
        echo ADReSS result for step ${step}
        # for split in train test; do
        for split in test; do
            test_split=$split
            n_class=2
            python inference_adress.py \
                --manifest_dir $tgt_dir/ADReSS \
                --hifigan_dir $PWD/vocoder \
                --target_speakers $dpo_target_speakers \
                --exp_dir $exp_dir \
                --classifier_dir $classifier_dir \
                --classifier_type $classifier_type \
                --out_dir $exp_dir/adress_${test_split}_${n_class}class_step${step} \
                --split $test_split \
                --ckpt_name ddpo_vc_step${step}.pt \
                --n_class $n_class --part 0 --n_parts 1
            cp $exp_dir/${split}.tsv $exp_dir/${split}_step${step}.tsv
            cp $exp_dir/${split}.lbl $exp_dir/${split}_step${step}.lbl
        done
    done
fi

if [ $stage -le 41 ] && [ $stop_stage -ge 41 ]; then
    classifier_dir=$PWD/exp/ddpo_vc_adress_fhs_gold92_wavlm_L18_whisper_synthetic_stylerewardweight0.0_pretrainlossweight0.0_v2
    conda activate knnvc_whisper
    manifest_dir=$exp_dir
    step=1000
    mv $manifest_dir/dementia_classifier_on_deid_step${step}/dementia_classifier.pt $manifest_dir/dementia_classifier_on_deid_step${step}/dementia_classifier_bkp.pt
    python train_whisper_classifier_adress.py \
        --manifest_dir $manifest_dir --exp_dir $manifest_dir/dementia_classifier_on_deid_step${step} #--seed_model_dir $classifier_dir
    conda deactivate
fi

if [ $stage -le 42 ] && [ $stop_stage -ge 42 ]; then
    classifier_dir=$PWD/exp/ddpo_vc_adress_fhs_gold92_wavlm_L18_whisper_synthetic_stylerewardweight0.0_pretrainlossweight0.0_v2
    echo ADReSS result for base model
    for split in train test; do
        test_split=$split
        n_class=2
        python inference_adress.py \
            --manifest_dir $tgt_dir/ADReSS \
            --hifigan_dir $PWD/vocoder \
            --target_speakers $dpo_target_speakers \
            --exp_dir $init_model_dir \
            --classifier_dir $classifier_dir \
            --ckpt_name vc.pt \
            --out_dir $init_model_dir/${test_split}_${n_class}class \
            --split $test_split \
            --n_class $n_class --part 0 --n_parts 1 \
            --classifier_type whisper
    done
fi

if [ $stage -le 43 ] && [ $stop_stage -ge 43 ]; then
    classifier_dir=$PWD/exp/ddpo_vc_adress_fhs_gold92_wavlm_L18_whisper_synthetic_stylerewardweight0.0_pretrainlossweight0.0_v2
    conda activate knnvc_whisper
    python train_whisper_classifier_adress.py \
        --manifest_dir $init_model_dir --exp_dir $init_model_dir/dementia_classifier_on_deid --seed_model_dir $classifier_dir
    conda deactivate
fi

if [ $stage -le 50 ] && [ $stop_stage -ge 50 ]; then
    classifier_dir=/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/ddpo_vc/exp/ddpo_vc_adress_fhs_gold92_wavlm_L18_whisper_synthetic_stylerewardweight0.0_pretrainlossweight0.0_v2 
    #for step in 1000 2000 3000 4000 0; do
    #for step in 1000; do
    for step in 0; do
        echo FHS Gold 92 result for step ${step}
        for test_split in train val; do
            n_class=2
            python inference_fhs_gold92.py \
                --manifest_dir $tgt_dir/FHS_GOLD \
                --hifigan_dir $PWD/vocoder \
                --target_speakers $dpo_target_speakers \
                --exp_dir $exp_dir \
                --classifier_dir $classifier_dir \
                --ckpt_name ddpo_vc_step${step}.pt \
                --out_dir $exp_dir/fhs_gold92/step${step}/${test_split}_${n_class}class \
                --split $test_split \
                --n_class $n_class --part 0 --n_parts 1
        done
    done
fi

if [ $stage -le 60 ] && [ $stop_stage -ge 60 ]; then
    conda activate knnvc_whisper
    manifest_dir=$exp_dir/fhs_gold92/step1000
    #manifest_dir=$exp_dir/fhs_gold92/step0
    python train_whisper_classifier_fhs_gold92.py \
        --manifest_dir $manifest_dir --exp_dir $manifest_dir --seed_model_dir $classifier_dir
    conda deactivate
fi

if [ $stage -le 70 ] && [ $stop_stage -ge 70 ]; then
    echo UTMOS on FHS Gold 92
#    python utils/eval_utmos.py --audio_dirs /data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_gold92/wavs
#    python utils/eval_utmos.py --audio_dirs $exp_dir/fhs_gold92/step1000/train_2class $exp_dir/fhs_gold92/step1000/val_2class
#    python utils/eval_utmos.py --audio_dirs $exp_dir/fhs_gold92/step0/train_2class $exp_dir/fhs_gold92/step0/val_2class
    echo UTMOS on ADReSS
#    python utils/eval_utmos.py --audio_dirs $exp_dir/adress_train_2class_step1000 $exp_dir/adress_test_2class_step1000
    python utils/eval_utmos.py --audio_dirs $exp_dir/adress_test_2class_step1000
#    python utils/eval_utmos.py --audio_dirs $exp_dir/adress_test_2class_step0
#    python utils/eval_utmos.py --audio_dirs /data/sls/scratch/limingw/workplace/speaker_anonymization/data/adress/wavs
fi
