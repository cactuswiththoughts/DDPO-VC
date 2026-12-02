import argparse
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument('--in-path')
parser.add_argument('--out-path')
parser.add_argument('--n-parts', type=int)
args = parser.parse_args()

dfs = []
for i in range(args.n_parts):
    in_path = args.in_path.format(i)
    df = pd.read_csv(in_path)
    dfs.append(df)

df = pd.concat(dfs)
df.to_csv(args.out_path)

