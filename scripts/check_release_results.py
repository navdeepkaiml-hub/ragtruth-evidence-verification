"""Recompute selected test-set metrics from the released score-only table."""
import csv
import gzip
import math
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def average_precision(rows, key):
    """Non-interpolated AP, grouping identical scores as one threshold."""
    ranked = sorted(rows, key=lambda row: float(row[key]), reverse=True)
    total_positive = sum(int(row['label']) for row in ranked)
    seen = positive = 0
    ap = 0.0
    for _, group in groupby(ranked, key=lambda row: float(row[key])):
        batch = list(group)
        added = sum(int(row['label']) for row in batch)
        seen += len(batch)
        positive += added
        ap += added / total_positive * positive / seen
    return ap

def main():
    with gzip.open(ROOT / 'results/claim_scores.csv.gz', 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    positives = sum(int(row['label']) for row in rows)
    groups = len(set(row['source_group'] for row in rows))
    misses = sum(1 - int(row['hit5']) for row in rows)
    assert (n, positives, groups, misses) == (18934, 1559, 450, 3473)
    archived = average_precision(rows, 'archived_top5')
    exhaustive = average_precision(rows, 'exhaustive')
    fresh = average_precision(rows, 'fresh_top5')
    assert math.isclose(archived, 0.21592684108141066, abs_tol=1e-9)
    assert math.isclose(exhaustive, 0.23219, abs_tol=0.00001)
    print(f'Test claims: {n:,}, positive: {positives:,}, source groups: {groups}')
    print(f'Positive prevalence: {positives/n:.4f}')
    print(f'Archived top-five AP: {archived:.5f}')
    print(f'Fresh top-five AP: {fresh:.5f}')
    print(f'Exhaustive evidence AP: {exhaustive:.5f}')
    print(f'Exhaustive minus archived AP: {exhaustive-archived:+.5f}')
    print(f'BART-defined best-evidence misses: {misses:,}/{n:,} ({misses/n:.2%})')
    print('Release checks passed.')

if __name__ == '__main__':
    main()
