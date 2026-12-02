#!/usr/bin/env python3
"""Create an HTML audio comparison demo for ADReSS anonymization outputs."""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


DEFAULT_ROOT = Path("/data/sls/scratch/limingw/workplace/speaker_anonymization")
DEFAULT_OUTPUT = DEFAULT_ROOT / "audio_demos" / "adress_s001_test_2class_comparison"


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    wav_dir: Path


def default_methods() -> list[Method]:
    ddpo_exp = (
        DEFAULT_ROOT
        / "DiffAnon/ddpo_vc/exp/ddpo_vc_trainable_reward_adress_wavlm_L18_50diffsteps_advclip"
    )
    return [
        Method(
            "original",
            "Original",
            ddpo_exp / "test_2class_step0/original",
        ),
        Method(
            "linearvc",
            "LinearVC",
            DEFAULT_ROOT / "DiffAnon/ddpo_vc/exp/linearvc_adress/S001/test_2class/deid",
        ),
        Method(
            "vevo",
            "vevo",
            DEFAULT_ROOT / "data/adress_vevotimbre/S001/wavs",
        ),
        Method(
            "valle",
            "VALL-E",
            DEFAULT_ROOT / "data/adress_valle/S001/wavs",
        ),
        Method(
            "ddpo_base",
            "DDPO-VC (base)",
            ddpo_exp / "test_2class_step0/deid",
        ),
        Method(
            "ddpo_rl",
            "DDPO-VC (RL)",
            ddpo_exp / "test_2class_step1000/deid",
        ),
    ]


def wav_map(wav_dir: Path) -> dict[str, Path]:
    if not wav_dir.exists():
        return {}
    return {path.stem: path for path in sorted(wav_dir.glob("*.wav"))}


def rms_dbfs(wav_path: Path) -> float:
    audio, _ = sf.read(wav_path, dtype="float32", always_2d=False)
    if not audio.size:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * np.log10(max(rms, np.finfo(np.float64).tiny))


def choose_utterances(
    method_to_wavs: dict[str, dict[str, Path]],
    required_keys: list[str],
    n_examples: int,
    min_ddpo_rms_dbfs: float,
) -> list[str]:
    if not required_keys:
        raise ValueError("No methods with WAV files were found.")

    shared_ids: set[str] | None = None
    for key in required_keys:
        ids = set(method_to_wavs[key])
        shared_ids = ids if shared_ids is None else shared_ids & ids

    utterance_ids = sorted(
        utterance_id
        for utterance_id in shared_ids or []
        if all(
            rms_dbfs(method_to_wavs[key][utterance_id]) >= min_ddpo_rms_dbfs
            for key in ("ddpo_base", "ddpo_rl")
            if key in required_keys
        )
    )
    if len(utterance_ids) < n_examples:
        raise ValueError(
            f"Only found {len(utterance_ids)} shared utterances with DDPO RMS "
            f"at least {min_ddpo_rms_dbfs:.1f} dBFS; need {n_examples}."
        )
    return utterance_ids[:n_examples]


def normalize_and_copy_wav(src: Path, dst: Path, target_peak: float) -> None:
    audio, sample_rate = sf.read(src, dtype="float32", always_2d=False)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.0:
        audio = audio * (target_peak / peak)

    source_info = sf.info(src)
    subtype = source_info.subtype if source_info.subtype != "UNKNOWN" else "PCM_16"
    sf.write(dst, audio, sample_rate, subtype=subtype)


def copy_wavs(
    methods: list[Method],
    method_to_wavs: dict[str, dict[str, Path]],
    utterance_ids: list[str],
    assets_dir: Path,
    target_peak: float,
) -> dict[tuple[str, str], str]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[tuple[str, str], str] = {}
    for utterance_id in utterance_ids:
        for method in methods:
            src = method_to_wavs.get(method.key, {}).get(utterance_id)
            if src is None:
                continue
            dst_name = f"{method.key}__{src.name}"
            dst = assets_dir / dst_name
            normalize_and_copy_wav(src, dst, target_peak)
            copied[(utterance_id, method.key)] = f"wavs/{dst_name}"
    return copied


def audio_cell(relative_path: str | None) -> str:
    if relative_path is None:
        return '<td class="audio-cell"><span class="missing">missing</span></td>'
    safe_path = html.escape(relative_path, quote=True)
    return (
        '<td class="audio-cell">'
        f'<audio controls preload="metadata" src="{safe_path}"></audio>'
        "</td>"
    )


def render_html(
    methods: list[Method],
    utterance_ids: list[str],
    copied: dict[tuple[str, str], str],
    missing_methods: list[Method],
    target_peak: float,
    min_ddpo_rms_dbfs: float,
) -> str:
    header_cells = "\n            ".join(
        f'<th scope="col">{html.escape(method.label)}</th>' for method in methods
    )
    rows = []
    for index, utterance_id in enumerate(utterance_ids, start=1):
        cells = [
            f'<td class="row-number">{index}</td>',
            f'<th class="utterance" scope="row"><code>{html.escape(utterance_id)}</code></th>',
        ]
        cells.extend(audio_cell(copied.get((utterance_id, method.key))) for method in methods)
        rows.append("<tr>\n              " + "\n              ".join(cells) + "\n            </tr>")
    rows_html = "\n          ".join(rows)

    missing_note = ""
    if missing_methods:
        missing_labels = ", ".join(method.label for method in missing_methods)
        missing_note = (
            f"<p class=\"note\">No WAV files were found for: "
            f"{html.escape(missing_labels)}. Those columns are marked missing.</p>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Speaker De-Identification on ADReSS</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f7f8fa;
      --panel: #ffffff;
      --text: #1c2430;
      --muted: #647084;
      --line: #d9dee7;
      --accent: #0f766e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }}
    main {{
      max-width: 1500px;
      margin: 0 auto;
      padding: 28px 18px 40px;
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 26px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    .subtitle, .note {{
      margin: 0 0 18px;
      color: var(--muted);
      font-size: 14px;
    }}
    .note {{
      color: #8a4b00;
      background: #fff7e6;
      border: 1px solid #f2d59b;
      padding: 10px 12px;
      border-radius: 6px;
    }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    table {{
      width: max-content;
      min-width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      border-right: 1px solid var(--line);
      padding: 10px 12px;
      text-align: left;
      vertical-align: middle;
      font-size: 13px;
    }}
    th:last-child, td:last-child {{ border-right: 0; }}
    th {{
      position: sticky;
      top: 0;
      background: #eef2f7;
      color: #253044;
      font-weight: 700;
      white-space: nowrap;
    }}
    tr:last-child td {{ border-bottom: 0; }}
    tr:last-child th {{ border-bottom: 0; }}
    .row-number {{
      width: 44px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}
    .utterance {{
      position: static;
      width: 180px;
      min-width: 180px;
      background: var(--panel);
      color: var(--text);
      font-weight: 500;
    }}
    .audio-cell {{
      width: 224px;
      min-width: 224px;
    }}
    code {{
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
      font-size: 12px;
      color: #0b5f59;
      white-space: nowrap;
    }}
    audio {{
      width: 200px;
      height: 40px;
      display: block;
    }}
    .missing {{
      color: var(--muted);
      font-style: italic;
    }}
  </style>
</head>
<body>
  <main>
    <h1>Speaker De-Identification on ADReSS</h1>
    <p class="subtitle">{len(utterance_ids)} shared utterances with audible DDPO outputs (RMS at least {min_ddpo_rms_dbfs:.1f} dBFS), peak-normalized to {target_peak:.2f}.</p>
    {missing_note}
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th scope="col">#</th>
            <th scope="col">Utterance</th>
            {header_cells}
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>
  </main>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument(
        "--target-peak",
        type=float,
        default=0.95,
        help="Normalize each copied WAV to this absolute peak (default: 0.95).",
    )
    parser.add_argument(
        "--min-ddpo-rms-dbfs",
        type=float,
        default=-45.0,
        help="Minimum source RMS for both DDPO outputs (default: -45 dBFS).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Create the demo even if one or more requested methods has no WAV files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.target_peak <= 1.0:
        raise SystemExit("--target-peak must be greater than 0 and at most 1.")

    methods = default_methods()
    method_to_wavs = {method.key: wav_map(method.wav_dir) for method in methods}
    missing_methods = [method for method in methods if not method_to_wavs[method.key]]

    if missing_methods and not args.allow_missing:
        lines = ["No WAV files found for one or more requested methods:"]
        lines.extend(f"  - {method.label}: {method.wav_dir}" for method in missing_methods)
        lines.append("Use --allow-missing to generate a partial demo.")
        raise SystemExit("\n".join(lines))

    required_keys = [method.key for method in methods if method not in missing_methods]
    utterance_ids = choose_utterances(
        method_to_wavs,
        required_keys,
        args.num_examples,
        args.min_ddpo_rms_dbfs,
    )

    output_dir = args.output_dir
    assets_dir = output_dir / "wavs"
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = copy_wavs(
        methods,
        method_to_wavs,
        utterance_ids,
        assets_dir,
        args.target_peak,
    )
    html_text = render_html(
        methods,
        utterance_ids,
        copied,
        missing_methods,
        args.target_peak,
        args.min_ddpo_rms_dbfs,
    )
    html_path = output_dir / "index.html"
    html_path.write_text(html_text, encoding="utf-8")

    print(f"Wrote {html_path}")
    print(f"Copied {len(copied)} WAV files into {assets_dir}")
    print("Utterances:")
    for utterance_id in utterance_ids:
        print(f"  {utterance_id}")


if __name__ == "__main__":
    main()
