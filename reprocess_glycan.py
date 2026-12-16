#!/usr/bin/env python3
'''
CMD line tool to reprocess glycan extraction results.

Scoping (which glycans are processed) — one of these is required:
    --figure-num 1 3        reprocess figures 1 and 3 (by image_count)
    --glycan-id G1.1 G3.5  reprocess only those specific glycan GIDs
    (Flags can be combined: union of all matching figures/glycans.)

    --special-glycan-cutoff:   N --> reprocess figures where special_glycan_count >= N
    GlycanAPIProcessor always runs on all glycans regardless of scope.

Annotation mode (what gets annotated):
    Only special links get a carbon number (parent_bond).
    All three special categories are active by default:
        Core Fuc at diagonal (C3/C6)       -> carbon annotated
        GlcNAc at perpendicular (C2/C8)    -> carbon annotated
        NeuAc/NeuGc at diagonal (C3/C6)    -> carbon annotated
        All other links                    -> left as ? in IUPAC

    Special category selection:
    --annotate-core-fuc     Annotate only core Fuc links (C3/C6).
    --annotate-glcnac       Annotate only antenna GlcNAc links (C2/C8).
    --annotate-sialic       Annotate only NeuAc/NeuGc links (C3/C6).
    When any of the above are specified, only those categories are active.
    When none are specified, all three categories are active (default).

    --annotate-anomer       Also set anomers on special monos that received a carbon
                            number (Fuc/NeuAc/NeuGc -> alpha, GlcNAc -> beta). Non-special monos keep ?.

Usage examples:
    python reprocess_glycan.py --job-id <old_job_id>
    python reprocess_glycan.py --result-json <path/to/xxx_job.json>
    python reprocess_glycan.py --job-id <id> --figure-num 1 3
    python reprocess_glycan.py --job-id <id> --glycan-id G1.1 G3.5
    python reprocess_glycan.py --job-id <id> --annotate-anomer
    python reprocess_glycan.py --job-id <id> --annotate-sialic --annotate-anomer
    python reprocess_glycan.py --job-id <id> --annotate-core-fuc --annotate-sialic
    python reprocess_glycan.py --job-id <id> --max-angle-distance 35
    python reprocess_glycan.py --job-id <id> --special-cutoff 3
'''

import argparse, os, configparser, json

from BKGlycanExtractor import GlycanAPIProcessor
from BKGlycanExtractor.glycansemantics import GlycanAnnotation
from WebApplication.processjob import ReprocessJob

def _write_results_json(job):
    # In the webapp, APIFramework writes results.json automatically via on_task_finished()
    # using its result_cache, which carries the submission_detail template from submit().
    # The CMD tool bypasses APIFramework entirely, so we replicate that template here.
    submission_detail = {
        k: v for k, v in job.task_detail.items()
        if not k.startswith('_') and k not in ReprocessJob._INTERNAL_TASK_KEYS
    }
    pdf_basename = os.path.splitext(job.original_file_name)[0]
    results_json = {
        'id': job.id,
        'state': 'Complete',
        'status': '',
        'finished': True,
        'error': [],
        'submission_detail': submission_detail,
        'result': {
            'figures': job.get_results(),
            'annotated_pdf_file': pdf_basename + '.annotated.pdf',
            'annotated_tsv_file': pdf_basename + '.annotated.tsv',
        },
    }
    results_path = os.path.join(job.workdir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results_json, f, indent=2, sort_keys=True)
    return results_path

# CMD tool needs to be able to acess config. After shifting to using API's and Web UI, ReprocessJob will have
# access to the config automatically via APIFrameworks config reader
def _load_app_config():
    cfg = configparser.ConfigParser()
    ini_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'WebApplication')
    cfg.read([
        os.path.join(ini_dir, 'GlyImageExtractor.ini'),
        os.path.join(ini_dir, 'GlyImageExtractor.local.ini'),
    ])
    section = 'GlyImageExtractor'
    if cfg.has_section(section):
        return {k: v for k, v in cfg.items(section) if v}
    return {}

def main():
    parser = argparse.ArgumentParser(
        description='Reprocess glycan extraction results into a new job directory',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- input ---
    parser.add_argument('--job-id', help='Old job ID to reprocess')
    parser.add_argument('--result-json', help='Path to old result JSON file (xxx_job.json)')

    # --- scope ---
    parser.add_argument('--figure-num', type=int, nargs='+', metavar='N',
                        help='Reprocess only these figure numbers by image_count (e.g. --figure-num 1 3). '
                             'GlycanAPIProcessor still runs on all figures.')
    parser.add_argument('--glycan-id', nargs='+', metavar='GID',
                        help='Reprocess only these glycan GIDs (e.g. --glycan-id G1.1 G3.5). '
                             'GlycanAPIProcessor still runs on all glycans.')
    parser.add_argument('--special-glycan-cutoff', type=int, metavar='N',
                        help='Reprocess only figures where special_glycan_count >= N '
                             '(selects figures by their stored is_special_figure threshold).')

    # --- annotation mode ---
    parser.add_argument('--annotate-anomer', action='store_true',
                        help='Set anomer on special monos that received a carbon number '
                             '(Fuc/NeuAc/NeuGc -> alpha, GlcNAc -> beta). Non-special monos keep ?.')

    # --- special category selection ---
    parser.add_argument('--annotate-core-fuc', action='store_true',
                        help='Annotate core Fuc links (diagonal C3/C6). '
                             'When any category flag is given, only those categories are active.')
    parser.add_argument('--annotate-glcnac', action='store_true',
                        help='Annotate antenna GlcNAc links (perpendicular C2/C8).')
    parser.add_argument('--annotate-sialic', action='store_true',
                        help='Annotate NeuAc/NeuGc links (diagonal C3/C6).')

    # --- geometry ---
    parser.add_argument('--max-angle-distance', type=float, default=22.5,
                        help='Max degrees from a theoretical bond angle to still assign a carbon '
                             '(default: 22.5). Increase if bonds are not being assigned.')

    args = parser.parse_args()

    if not args.job_id and not args.result_json:
        parser.error('Either --job-id or --result-json is required.')

    if not args.figure_num and not args.glycan_id and args.special_glycan_cutoff is None:
        parser.error('One of --figure-num, --glycan-id, or --special-cutoff is required.')

    # If any category flag is specified, only those categories are active.
    # If none are specified, all three are active (default behaviour).
    any_category = args.annotate_core_fuc or args.annotate_glcnac or args.annotate_sialic
    annotate_core_fuc = args.annotate_core_fuc if any_category else True
    annotate_glcnac   = args.annotate_glcnac   if any_category else True
    annotate_sialic   = args.annotate_sialic   if any_category else True

    task_detail = {'processor': 'ReprocessJob'}
    if args.job_id:
        task_detail['old_job_id'] = args.job_id
    else:
        task_detail['result_json_path'] = args.result_json

    figure_nums = list(args.figure_num) if args.figure_num else []
    if args.special_glycan_cutoff is not None:
        result_json_path = args.result_json
        if not result_json_path and args.job_id:
            base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'WebApplication')
            old_workdir = os.path.join(base_dir, 'static', 'files', args.job_id)
            output_dir = os.path.join(old_workdir, 'output')
            json_files = [f for f in os.listdir(output_dir) if f.endswith('_job.json')]
            if not json_files:
                parser.error(f'No result JSON found in {output_dir}')
            result_json_path = os.path.join(output_dir, json_files[0])
        with open(result_json_path) as f:
            old_data = json.load(f)
        for fig in old_data.get('result', {}).get('figures', []):
            if fig.get('special_glycan_count', 0) >= args.special_glycan_cutoff:
                fig_num = fig.get('image_count')
                if fig_num is not None and fig_num not in figure_nums:
                    figure_nums.append(fig_num)
        if not figure_nums and not args.glycan_id:
            print(f'No figures found with special_glycan_count >= {args.special_glycan_cutoff}')
            return

    job = ReprocessJob(
        task_detail,
        config=_load_app_config(),
        postprocess_steps=[
            GlycanAnnotation(
                annotate_anomer=args.annotate_anomer,
                max_angle_distance=args.max_angle_distance,
                annotate_core_fuc=annotate_core_fuc,
                annotate_glcnac=annotate_glcnac,
                annotate_sialic=annotate_sialic,
            ),
            GlycanAPIProcessor(display='extended'),
        ],
        figure_ids=figure_nums if figure_nums else args.figure_num,
        glycan_ids=args.glycan_id,
    )
    print(f"New job ID: {job.id}")

    job.process_file()

    results_path = _write_results_json(job)
    print(f"Result JSON: {results_path}")


if __name__ == '__main__':
    main()
