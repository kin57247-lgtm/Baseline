#!/usr/bin/env python3
"""Read an already-scored run and export source coverage into a separate directory."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal583_runtime.source_coverage import write_coverage_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve(); output = args.out_dir.resolve()
    if output.is_relative_to(run):
        parser.error('Use a separate output directory to retain the original run unchanged')
    with patch('socket.socket.connect', side_effect=RuntimeError('Coverage audit is offline')):
        payload = write_coverage_audit(run, run/'evaluated/reassessment_temporal583_v3', output)
    print(json.dumps({'output_dir': str(output), 'groups': payload['groups'], 'model_api_calls': 0},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
