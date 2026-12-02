import argparse
import sys
sys.path.append('speaker_encoder/')
import torch
from pathlib import Path
from tqdm import tqdm
import encoder.inference as spk_encoder


# Extract speaker embeddings from the original speaker encoder in DiffVC
def get_embed(spk_encoder, wav_paths):
    embeds = []
    for wav_path in tqdm(wav_paths):
        wav_preprocessed = spk_encoder.preprocess_wav(wav_path)
        embeds.append(spk_encoder.embed_utterance(wav_preprocessed))
    embed = np.stack(embeds).mean(0)
    return embed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tsv-path', default='../data/libritts/train_clean_100.tsv')
    parser.add_argument('--spk-encoder-ckpt', default='../')
    parser.add_argument('--out-path', default='../data/libritts/spk_embs/train_clean_100.npy')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu' 
    spk_encoder.load_model(Path(args.spk_encoder_ckpt), device=device)

    with open(args.tsv_path, 'r') as f:
        lines = f.read().strip().split('\n')
        root = lines.pop(0)
        wav_paths = [l.strip().split('\t')[0] for l in lines]
        embeds = get_embed(spk_encoder, wav_paths)
        np.save(args.out_path, embeds)

if __name__ == '__main__':
    main()
