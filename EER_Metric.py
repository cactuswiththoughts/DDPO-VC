""" The Equal Error Rate (EER) for speaker verification was calculated using the Librosa package with MFCC features.
The input file, 'Input.csv', contains three columns: 'id' (the unique identifier for each speaker), 
'speech_path' (the path to the original speech file), and 'speech_anonymized_path' (the path to the corresponding anonymized speech file).
The EER is computed based on the MFCC features extracted from both the original and anonymized speech files.
"""
import argparse
import librosa
import numpy as np
import pandas as pd
import torch
import torchaudio

from sklearn.metrics import roc_curve, auc
from tqdm import tqdm
from speechbrain.inference import EncoderClassifier


parser = argparse.ArgumentParser()
parser.add_argument('--orig-csv-path', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_gold92_long_patient_only/fold_1/{}/test_features.csv')
parser.add_argument('--deid-csv-path', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/data/fhs_gold92_long_patient_only/fold_1/{}/test_features.csv')
parser.add_argument('--out-path', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/knn-fvc/exp/fhs_gold92_knn_fvc_patient_only/5spks/fold_1/eer.txt')
parser.add_argument('--target-speakers', default='')
parser.add_argument('--vc-key', default='converted')
parser.add_argument('--feature-type', choices={'ecapa', 'mfcc'}, default='ecapa')
parser.add_argument('--baseline', action='store_true')
args = parser.parse_args()

classifier = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir='tmpdir')
classifier.hparams.label_encoder.ignore_len()

# Function to extract MFCC features from audio files
def extract_features(file_path, feat_type='ecapa'):
    # Load audio file
    if feat_type == 'mfcc': 
        raise ValueError('feature type mfcc is deprecated, please use ecapa tdnn feature instead')
        y, sr = librosa.load(file_path)  # Set sampling rate to 16kHz
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=y, sr=sr)
        
        # Calculate mean MFCC coefficients
        mean_mfccs = np.mean(mfccs, axis=1)
        return mean_mfccs
    else:
        y, sr = torchaudio.load(file_path)
        embedding = classifier.encode_batch(y)
        return embedding.squeeze().detach().cpu().numpy()


# Function to extract embeddings from audio files
def extract_embeddings(df, file_path, feat_type):
    embeddings = {}
    for _, row in tqdm(df.iterrows(), total=len(df['id'])):
        speaker_id = row['id']
        speech_path = row[file_path]
        
        # Extract features
        if speaker_id in embeddings:
            if len(embeddings[speaker_id]) > 10:
                continue
        features = extract_features(speech_path, feat_type)
        
        if speaker_id not in embeddings:
            embeddings[speaker_id] = []
        embeddings[speaker_id].append(features)
    
    return embeddings

# Function to compute EER
def compute_eer(original_embeddings, altered_embeddings):
    similarities = []
    labels = []

    # Compare each embedding in original_embeddings with all embeddings in altered_embeddings
    for speaker_id, orig_emb_list in tqdm(original_embeddings.items()):
        for orig_emb in orig_emb_list:
            for speaker_id_alt, alt_emb_list in altered_embeddings.items():
                for alt_emb in alt_emb_list:
                    similarity = np.dot(orig_emb, alt_emb) / (np.linalg.norm(orig_emb) * np.linalg.norm(alt_emb))
                    similarities.append(similarity)
                    labels.append(1 if speaker_id == speaker_id_alt else 0)

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(labels, similarities, pos_label=1)
    fnr = 1 - tpr

    # Find the threshold where FPR equals FNR
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]

    # Calculate AUC score
    roc_auc = auc(fpr, tpr)

    return eer, roc_auc

eers = []
for tgt_spk in args.target_speakers.split(','):
    # Load datasets
    orig_df = pd.read_csv(args.orig_csv_path.format(tgt_spk))
    deid_df = pd.read_csv(args.deid_csv_path.format(tgt_spk))
    # deid_df['speech_path'] = deid_df[args.vc_key]

    if 'speaker_labels' in orig_df:
        orig_df['id'] = orig_df['speaker_labels']
        deid_df['id'] = orig_df['id']

    # Extract embeddings for original and altered datasets
    original_embeddings = extract_embeddings(orig_df, args.vc_key, args.feature_type)
    altered_embeddings = extract_embeddings(deid_df, args.vc_key, args.feature_type)

    # Calculate EER
    eer, roc_auc = compute_eer(original_embeddings, altered_embeddings)

    print(f'Target speaker: {tgt_spk}', flush=True)
    print(f'Equal Error Rate (EER): {eer * 100}', flush=True)
    print(f'Area Under the ROC Curve (AUC): {roc_auc * 100}', flush=True)
    with open(args.out_path.format(tgt_spk), 'w') as f:
        print(f'EER: {eer * 100}', file=f)
        print(f'AUC: {roc_auc * 100}', file=f)
    eers.append(eer)

avg_eer = np.asarray(eers).mean()
with open(args.out_path.format(''), 'w') as f:
    print(f'Average EER: {avg_eer * 100}')
    print(avg_eer, file=f)
