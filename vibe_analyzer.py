import os
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple, Generator

from tqdm import tqdm

try:
    from transformers import pipeline
except Exception:
    pipeline = None

GOOD_EMOTIONS = {
    'admiration', 'approval', 'caring', 'gratitude', 'joy', 'love', 'optimism', 'relief'
}

TEXT_KEYS = {'text', 'verse', 'translation', 'content', 'body'}
ID_KEYS = {'id', 'verse_id', 'verseid', 'verse_no', 'verse_no', 'verseNumber', 'verse_number', 'chapter', 'chapter_no', 'chapter_number'}


def find_english_files(root: str) -> List[Path]:
    files = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            if ('en' in low or 'english' in low) and low.endswith('.json'):
                files.append(Path(dirpath) / fn)
    return files


def load_json(path: Path) -> Any:
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        return json.load(f)


def _get_id_from_dict(d: Dict[str, Any]) -> str:
    # look for common id keys
    for k in d.keys():
        kl = k.lower()
        if kl in ID_KEYS and not isinstance(d[k], (dict, list)):
            return str(d[k])
    # attempt chapter+verse
    if 'chapter' in d and 'verse' in d:
        return f"{d.get('chapter')}:{d.get('verse')}"
    if 'chapter' in d and 'verse_number' in d:
        return f"{d.get('chapter')}:{d.get('verse_number')}"
    return ''


def extract_texts(obj: Any, path: List[str] = None) -> Generator[Tuple[str, str], None, None]:
    if path is None:
        path = []

    if isinstance(obj, dict):
        # If dict directly contains a text field, yield it
        for k, v in obj.items():
            if k.lower() in TEXT_KEYS and isinstance(v, str) and v.strip():
                vid = _get_id_from_dict(obj) or ('/'.join(path) if path else '')
                yield (vid or '/'.join(path), v.strip())
        # Recurse deeper
        for k, v in obj.items():
            yield from extract_texts(v, path + [str(k)])

    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            yield from extract_texts(item, path + [str(i)])

    elif isinstance(obj, str):
        # Fallback: detect verse-like locations and accept shorter lines
        s = obj.strip()
        if not s:
            return
        last = path[-1].lower() if path else ''
        parent = path[-2].lower() if len(path) >= 2 else ''
        is_verse_key = last.isdigit() or 'verse' in last or 'ayah' in last or last.startswith('v')
        parent_is_content = parent in TEXT_KEYS or 'content' in parent or 'vers' in parent or 'chapter' in parent
        # Accept shorter strings when they appear under verse-like keys/parents, otherwise require longer text
        if is_verse_key or parent_is_content or len(s) > 30:
            yield ('/'.join(path), s)


def batch(iterable, n=16):
    l = len(iterable)
    for i in range(0, l, n):
        yield iterable[i:i + n]


def analyze_file(
    file_path: Path,
    nlp,
    results_dir: Path,
    threshold: float = 0.6,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    data = load_json(file_path)
    entries = list(extract_texts(data))

    good_verses = []
    if not entries:
        return good_verses

    texts = [t for (_id, t) in entries]
    ids = [i for (i, _t) in entries]

    # process in batches
    for chunk_idx, chunk in enumerate(tqdm(list(batch(list(range(len(texts))), batch_size)), desc=f"Batches {file_path.name}", leave=False)):
        idxs = chunk
        texts_batch = [texts[i] for i in idxs]
        try:
            preds = nlp(texts_batch, truncation=True, padding=True, max_length=512)
        except TypeError:
            # some pipeline versions don't accept padding/truncation here
            preds = nlp(texts_batch)

        for bi, pred in enumerate(preds):
            original_index = idxs[bi]
            # pred is a list of {label,score}
            best_label, best_score = None, 0.0
            for item in pred:
                label = item['label'].lower()
                score = float(item['score'])
                if label in GOOD_EMOTIONS and score > best_score:
                    best_label, best_score = label, score
            if best_label and best_score > threshold:
                good_verses.append({
                    'source_file': str(file_path),
                    'verse_id': ids[original_index],
                    'text': texts[original_index],
                    'emotion': best_label,
                    'score': best_score,
                })

    # write per-file results
    out_name = results_dir / (file_path.stem + '_good.json')
    with open(out_name, 'w', encoding='utf-8') as f:
        json.dump(good_verses, f, ensure_ascii=False, indent=2)

    return good_verses


def main(data_dir: str, results_dir: str, threshold: float):
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if pipeline is None:
        raise RuntimeError('transformers not available. Install requirements and try again.')

    # Initialize model pipeline
    nlp = pipeline('text-classification', model='SamLowe/roberta-base-go_emotions', return_all_scores=True)

    files = find_english_files(str(data_dir))

    all_good = []
    for fp in tqdm(files, desc='Files'):
        try:
            good = analyze_file(fp, nlp, results_dir, threshold=threshold)
            all_good.extend(good)
        except Exception as e:
            print(f"Error processing {fp}: {e}")

    # write combined summary
    summary_path = results_dir / 'all_faiths_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_good, f, ensure_ascii=False, indent=2)

    print(f"Done. Processed {len(files)} files. Good verses found: {len(all_good)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Vibe analyzer for religious texts')
    parser.add_argument('--data-dir', default='data', help='Root data directory to scan')
    parser.add_argument('--results-dir', default='results', help='Output results directory')
    parser.add_argument('--threshold', type=float, default=0.6, help='Confidence threshold for Good emotions')
    args = parser.parse_args()

    main(args.data_dir, args.results_dir, args.threshold)
