"""Find recipes and evaluation contracts without dependencies, weights or compute."""
import argparse
import json

import _bootstrap
from directact_common.registry import ROOT, records

METHODS = {
    'flow_matching': 'FlowMatching',
    'endpoint_fm': 'Endpoint FM',
    'meanflow': 'MeanFlow',
    'directact': 'DirectAct',
}


def method_key(value):
    for key, label in METHODS.items():
        if value.casefold() in (key, label.casefold(), label.replace(" ", "").casefold()):
            return key
    raise argparse.ArgumentTypeError('Choose ' + ', '.join(METHODS.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['robotwin', 'libero', 'franka'])
    parser.add_argument('--method', type=method_key, metavar='METHOD')
    parser.add_argument('--evaluations', action='store_true', help='Show evaluation IDs instead of checkpoint IDs')
    parser.add_argument('--json', action='store_true', help='Print filtered records as JSON')
    args = parser.parse_args()
    checkpoints = records()
    by_id = {row['id']: row for row in checkpoints}
    rows = (json.loads((ROOT / 'configs/evaluation.json').read_text())['experiments']
            if args.evaluations else checkpoints)
    selected = []
    for row in rows:
        checkpoint = by_id[row['checkpoint_id']] if args.evaluations else row
        if args.benchmark and row['benchmark'] != args.benchmark:
            continue
        if args.method and checkpoint['method'] != args.method:
            continue
        selected.append((row, checkpoint))
    if args.json:
        print(json.dumps([dict(row, method_label=METHODS[checkpoint['method']])
                          for row, checkpoint in selected], indent=2))
        return
    print('Evaluation contracts' if args.evaluations else 'Checkpoint recipes · 14 published exports on Hugging Face')
    if not selected:
        print('No matching entries. Try removing a filter.')
        return
    table = [['ID', 'Method', 'H', 'K', 'Calls']]
    for row, checkpoint in selected:
        horizon = row['H'] if args.evaluations else row['prediction_horizon']
        prefix = ('/'.join(map(str, row['execution_schedule'])) if args.evaluations
                  else str(row['executed_prefix']))
        table.append([row['id'], METHODS[checkpoint['method']], str(horizon),
                      prefix, str(row['inference_steps'])])
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    for row in table:
        print('  '.join(cell.ljust(width) for cell, width in zip(row, widths)))
    print('\nH: predicted actions; K: executed prefix (slash = alternating schedule).')
    if args.evaluations:
        print('Inspect one: python3 scripts/evaluate.py ID')
    else:
        print('Inspect one: python3 scripts/checkpoints.py inspect ID')


if __name__ == '__main__':
    main()
