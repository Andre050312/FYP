"""Experiment C: spectral branch plus 0.1-probability training-only band mask."""
import importlib
import sys

if __name__ == '__main__':
    if any(a in sys.argv for a in ('--spectral-branch', '--train-random-band-mask-prob', '--mask-band')):
        raise SystemExit('This entry point fixes the spectral + mask method')
    sys.argv += ['--spectral-branch', '--train-random-band-mask-prob', '0.1',
                 '--output-root', 'output_Test/msu_repod_three_way_v1/spectral_mask']
    importlib.import_module('19_train_msu_repod_lead').main()
