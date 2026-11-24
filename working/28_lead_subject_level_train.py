"""LEADv2 subject-level training; two subjects per class, four chunks each."""
import importlib
import sys

if __name__ == '__main__':
    fixed = {'--subject-level-train', '--subjects-per-class', '--chunks-per-subject',
             '--spectral-branch', '--mask-band', '--train-random-band-mask-prob'}
    if any(a in sys.argv for a in fixed):
        raise SystemExit('This entry point fixes the subject-level training method')
    sys.argv += ['--subject-level-train', '--subjects-per-class', '2',
                 '--chunks-per-subject', '4', '--output-root',
                 'output_Test/msu_repod_subject_train_v1']
    importlib.import_module('19_train_msu_repod_lead').main()
