import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--in-path', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/data/FHS/train_800_diarized.tsv')
parser.add_argument('--tsv-path', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/data/FHS/train_200.tsv')
parser.add_argument('--out-path', default='/data/sls/scratch/limingw/workplace/speaker_anonymization/DiffAnon/data/FHS/train_200_diarized.tsv')
args = parser.parse_args()

with open(args.tsv_path, 'r') as f:
    lines = f.read().strip().split('\n')
    root = lines.pop(0)
    wav_ids = [l.strip().split('\t')[0] for l in lines]

with open(args.in_path, 'r') as f_in,\
    open(args.out_path, 'w') as f_out:
    lines = f_in.read().strip().split('\n')
    root = lines.pop(0)
    for l in lines:
        wav_id = l.strip().split('\t')[0]
        if wav_id in wav_ids:
            print(l, file=f_out)

