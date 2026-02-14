#!/usr/bin/env python3
"""
Visualization v4: strict selection and robust aggregation.

Rules:
- Islam: only Quran (quran_en.json)
- Christianity: only Bible (bible_english.json)
- Hinduism: only Rigveda, Yajurveda, AtharvaVeda, Bhagavad Gita

The script computes corpus sizes from the source JSONs, aggregates existing
`*_good.json` result files by matching `source_file` fields or filenames,
calculates normalized percentages, and writes charts + an HTML dashboard with
easy explanations and listed source books.
"""

import json
from pathlib import Path
from collections import Counter
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from vibe_analyzer import load_json, extract_texts

sns.set_palette('husl')
plt.style.use('seaborn-v0_8-darkgrid')

ROOT = Path('.')
DATA_ROOT = ROOT / 'data' / 'All-Religions-Json-main'
RESULTS_DIR = ROOT / 'results'
OUT_DIR = ROOT / 'visualizations_v4'
OUT_DIR.mkdir(exist_ok=True)

# Strict source basenames for each religion
SOURCES = {
    'Islam': ['quran_en.json'],
    'Christianity': ['bible_english.json'],
    'Hinduism': ['Rigveda_en.json', 'Yajurveda_en.json', 'AtharvaVeda_en.json', 'bhagavat_gita_english.json']
}


def find_source_paths(basenames: List[str]) -> List[Path]:
    paths = []
    for b in basenames:
        for p in DATA_ROOT.rglob('*'):
            if p.is_file() and p.name.lower() == b.lower():
                paths.append(p)
    return paths


def compute_corpus_for_paths(paths: List[Path]) -> int:
    total = 0
    for p in paths:
        try:
            data = load_json(p)
            total += sum(1 for _ in extract_texts(data))
        except Exception:
            continue
    return total


def load_all_results(results_dir: Path) -> List[Dict]:
    all_entries = []
    for f in results_dir.glob('*_good.json'):
        try:
            data = json.loads(f.read_text(encoding='utf-8'))
            if isinstance(data, list):
                # annotate with originating result file name if missing
                for entry in data:
                    if 'source_file' not in entry:
                        entry['source_file'] = str(f)
                all_entries.extend(data)
        except Exception:
            continue
    return all_entries


def assign_entries_to_religions(entries: List[Dict], sources_map: Dict[str, List[str]]) -> Dict[str, List[Dict]]:
    assigned = {r: [] for r in sources_map}
    for e in entries:
        sf = str(e.get('source_file', '')).lower()
        fname = Path(sf).name.lower()
        matched = False
        for r, basenames in sources_map.items():
            for b in basenames:
                if b.lower() in fname or (sf and b.lower() in sf):
                    assigned[r].append(e)
                    matched = True
                    break
            if matched:
                break
        # if not matched, try matching by result filename
        if not matched:
            # check entry was saved in a file that contains a known basename
            sourcefile = str(e.get('source_file', '')).lower()
            for r, basenames in sources_map.items():
                if any(b.lower() in sourcefile for b in basenames):
                    assigned[r].append(e)
                    matched = True
                    break
    return assigned


def build_metrics():
    # find source files and compute corpus sizes
    sources_found = {}
    corpus_sizes = {}
    for r, basenames in SOURCES.items():
        paths = find_source_paths(basenames)
        sources_found[r] = [str(p) for p in paths]
        corpus_sizes[r] = compute_corpus_for_paths(paths)

    # load results and assign
    all_entries = load_all_results(RESULTS_DIR)
    assigned = assign_entries_to_religions(all_entries, SOURCES)

    metrics = {}
    for r in SOURCES.keys():
        verses = assigned.get(r, [])
        good_count = len(verses)
        scores = [float(v.get('score', 0)) for v in verses if isinstance(v, dict)]
        avg_score = float(np.mean(scores)) if scores else 0.0
        emotions = Counter([v.get('emotion', 'unknown') for v in verses if isinstance(v, dict)])
        corpus = corpus_sizes.get(r, 0)
        percentage = (good_count / corpus * 100) if corpus > 0 else 0.0
        metrics[r] = {
            'sources': sources_found.get(r, []),
            'corpus_size': corpus,
            'good_count': good_count,
            'percentage': percentage,
            'avg_score': avg_score,
            'emotions': emotions,
            'scores': scores,
        }
    return metrics


def plot_and_save(metrics: Dict[str, Dict]):
    religions = list(metrics.keys())
    corpus = [metrics[r]['corpus_size'] for r in religions]
    good = [metrics[r]['good_count'] for r in religions]
    pct = [metrics[r]['percentage'] for r in religions]
    avg_scores = [metrics[r]['avg_score'] for r in religions]

    colors = ['#FF6B6B', '#4ECDC4', '#FFE66D']

    # Figure: corpus, good, pct, avg score
    fig, axs = plt.subplots(2, 2, figsize=(14,10))

    axs[0,0].bar(religions, corpus, color=colors)
    axs[0,0].set_title('Total Verses in Corpus (per religion)')
    axs[0,0].set_ylabel('Total verses')
    for i, v in enumerate(corpus):
        axs[0,0].text(i, v, f'{v:,}', ha='center', va='bottom')

    axs[0,1].bar(religions, good, color=colors)
    axs[0,1].set_title('Good Verses Found (absolute)')
    for i, v in enumerate(good):
        axs[0,1].text(i, v, f'{v:,}', ha='center', va='bottom')

    axs[1,0].bar(religions, pct, color=colors)
    axs[1,0].set_title('Normalized Percentage of Good Verses')
    axs[1,0].set_ylabel('Percentage (%)')
    for i, v in enumerate(pct):
        axs[1,0].text(i, v, f'{v:.2f}%', ha='center', va='bottom')

    axs[1,1].bar(religions, avg_scores, color=colors)
    axs[1,1].set_title('Average AI Confidence (for good verses)')
    axs[1,1].set_ylim(0,1)
    for i, v in enumerate(avg_scores):
        axs[1,1].text(i, v, f'{v:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    out = OUT_DIR / 'overview_v4.png'
    plt.savefig(out, dpi=300)
    plt.close()

    # Emotion heatmap (GOOD_EMOTIONS only)
    emotes = ['admiration','approval','caring','gratitude','joy','love','optimism','relief']
    mat = []
    for r in religions:
        row = [metrics[r]['emotions'].get(e,0) for e in emotes]
        mat.append(row)
    mat = np.array(mat)

    fig, ax = plt.subplots(figsize=(10,3))
    im = ax.imshow(mat, cmap='YlGn', aspect='auto')
    ax.set_xticks(range(len(emotes)))
    ax.set_xticklabels(emotes, rotation=45, ha='right')
    ax.set_yticks(range(len(religions)))
    ax.set_yticklabels(religions)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, int(mat[i,j]), ha='center', va='center', color='black')
    plt.title('Emotion counts (good emotions)')
    plt.tight_layout()
    out2 = OUT_DIR / 'emotion_heatmap_v4.png'
    plt.savefig(out2, dpi=300)
    plt.close()

    return out, out2


def write_html(metrics: Dict[str, Dict], imgs: List[Path]):
    html = []
    html.append('<!doctype html><html><head><meta charset="utf-8"><title>Vibe Dashboard v4</title></head><body>')
    html.append('<h1>Vibe Analyzer — Clean Comparison</h1>')
    html.append('<p><strong>Rules used:</strong> Islam = Quran only; Christianity = Bible only; Hinduism = Rigveda, Yajurveda, AtharvaVeda, Bhagavad Gita.</p>')
    html.append('<h2>Source books used (per religion)</h2><ul>')
    for r, m in metrics.items():
        html.append(f'<li><strong>{r}:</strong> ' + ', '.join(m['sources']) + f' — Corpus size: {m["corpus_size"]:,}</li>')
    html.append('</ul>')

    html.append('<h2>Charts</h2>')
    for img in imgs:
        html.append(f'<div style="margin:20px 0;"><img src="{img.name}" style="max-width:100%"></div>')

    html.append('<h2>Simple explanation (easy English)</h2>')
    html.append('<p>We counted all passages ("verses") in each selected book set. Then we used an AI model to find verses that show positive emotions (like joy, love, gratitude, caring, admiration, optimism, relief, approval) with confidence &gt; 60%.</p>')
    html.append('<p>Two ways to read the charts:</p><ol>')
    html.append('<li><strong>Absolute counts</strong> — how many good verses were found in total (larger texts naturally can have more).</li>')
    html.append('<li><strong>Normalized percentage</strong> — (good verses ÷ total verses) × 100 — this is the fair comparison between religions of different sizes.</li>')
    html.append('</ol>')

    html.append('</body></html>')
    out = OUT_DIR / 'dashboard_v4.html'
    out.write_text('\n'.join(html), encoding='utf-8')
    return out


def main():
    metrics = build_metrics()
    img1, img2 = plot_and_save(metrics)
    html = write_html(metrics, [img1, img2])
    print('Dashboard ready:', html)


if __name__ == '__main__':
    main()
