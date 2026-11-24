"""SZ external pilot: pretrained LEAD + band/stat branches + learned gate."""
import importlib
import sys

if __name__ == '__main__':
    fixed = {'--hybrid-gated', '--spectral-branch', '--mask-band',
             '--train-random-band-mask-prob', '--subject-level-train'}
    if any(arg in sys.argv for arg in fixed):
        raise SystemExit('This entry point fixes the gated hybrid method')
    sys.argv += ['--hybrid-gated', '--output-root',
                 'output_Test/msu_repod_hybrid_gated_v1']
    importlib.import_module('19_train_msu_repod_lead').main()
