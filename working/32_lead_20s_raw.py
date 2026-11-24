"""MSU/RepOD baseline: pretrained LEAD reads entire 20-second EEG windows."""
import importlib
import sys

if __name__ == '__main__':
    fixed = {'--chunk-seconds', '--batch-size', '--cwt-branch', '--spectral-branch',
             '--hybrid-gated', '--subject-level-train', '--mask-band',
             '--train-random-band-mask-prob'}
    if any(arg in sys.argv for arg in fixed):
        raise SystemExit('This entry point fixes the 20 s raw LEAD experiment')
    if '--output-root' not in sys.argv:
        sys.argv += ['--output-root', 'output_Test/msu_repod_20s_raw_v1']
    sys.argv += ['--chunk-seconds', '20', '--batch-size', '2']
    importlib.import_module('19_train_msu_repod_lead').main()
