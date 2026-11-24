"""Experiment B: LEADv2 plus five-band relative-power residual branch."""
import importlib
import sys

if __name__ == '__main__':
    if any(a in sys.argv for a in ('--spectral-branch', '--train-random-band-mask-prob', '--mask-band')):
        raise SystemExit('This entry point fixes the spectral-branch method')
    sys.argv += ['--spectral-branch', '--output-root', 'output_Test/msu_repod_three_way_v1/spectral']
    importlib.import_module('19_train_msu_repod_lead').main()
