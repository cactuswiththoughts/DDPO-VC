#!/bin/bash
#SBATCH -J ddpo_vc_whisper_adress
#SBATCH -o logs/%j_ddpo_vc_whisper_adress.out
#SBATCH -e logs/%j_ddpo_vc_whisper_adress.err
##SBATCH --qos=priority
#SBATCH --qos=regular
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --partition=a6

export HOME=/data/sls/scratch/limingw
export CONDA_ROOT=/data/sls/scratch/limingw/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate knnvc_whisper 

tgt_dir=/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/data/ADReSS
target_speakers=0-4437,1-0003,1-0755,1-1417,1-2385
dpo_target_speakers=S001,S003,S079,S087
cd ../
init_model_dir=$PWD/exp/ddpo_vc_fhs_wavlm_L18
init_classifier_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_whisper_v2
#exp_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_50diffsteps
#exp_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_whisper
style_reward_weight=0.5
pretrain_loss_weight=0.1
#pretrain_loss_weight=0.5
exp_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_whisper_synthetic_stylerewardweight${style_reward_weight}_pretrainlossweight${pretrain_loss_weight}
#exp_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_whisper_synthetic_stylerewardweight${style_reward_weight}
if [ ! -d $exp_dir ]; then
    mkdir -p $exp_dir
fi
ln -sf $init_model_dir/vc.pt $exp_dir/vc.pt
ln -sf $init_classifier_dir/dementia_classifier_last.pt $exp_dir/dementia_classifier.pt
echo $exp_dir

stage=50
stop_stage=50
if [ $stage -le 20 ] && [ $stop_stage -ge 20 ]; then
    for test_split in test; do
#    for test_split in test train; do
        for n_class in 2; do
            python inference_adress.py \
                --manifest_dir $tgt_dir \
                --hifigan_dir $PWD/vocoder \
                --target_speakers $dpo_target_speakers \
                --exp_dir $exp_dir \
                --ckpt_name vc.pt \
                --out_dir $exp_dir/${test_split}_${n_class}class \
                --split $test_split \
                --n_class $n_class --part 0 --n_parts 1
        done
    done
fi

if [ $stage -le 30 ] && [ $stop_stage -ge 30 ]; then
#    rm $exp_dir/ddpo_vc.pt
    rm $exp_dir/*.{png,wav}
    python train_dec_adress_ddpo_whisper_synthetic.py \
        --manifest_dir $tgt_dir \
        --vc_manifest_dir $tgt_dir \
        --hifigan_dir $PWD/vocoder \
        --target_speakers $target_speakers \
    	--dpo_target_speakers $dpo_target_speakers\
        --exp_dir $exp_dir \
        --start_step 0 \
        --batch_size 2 \
    	--accumulation_steps 16 \
    	--style_reward_weight $style_reward_weight \
    	--pretrain_loss_weight $pretrain_loss_weight \
        --ddpo_lr 2e-6 \
        --ddpo_steps 100000
fi

if [ $stage -le 50 ] && [ $stop_stage -ge 50 ]; then
    #classifier_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_50diffsteps_advclip
    classifier_dir=$PWD/exp/ddpo_vc_adress_wavlm_L18_whisper_v2
    for test_split in test; do
#    for test_split in test train; do
        for n_class in 2; do
            python inference_adress.py \
                --manifest_dir $tgt_dir \
                --hifigan_dir $PWD/vocoder \
                --target_speakers $dpo_target_speakers \
                --exp_dir $exp_dir \
        		--classifier_dir $classifier_dir \
                --ckpt_name ddpo_vc_step2000.pt \
                --out_dir $exp_dir/${test_split}_${n_class}class_step2000 \
                --split $test_split \
                --n_class $n_class --part 0 --n_parts 1
        done
    done
fi
