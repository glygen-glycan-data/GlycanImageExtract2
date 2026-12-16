import os
import sys
import requests
from urllib.parse import urljoin

from . glycanannotator import Config
from . glycansemantics import Figure_Postprocessor
from . glyomicsclient import GlyLookupClient, GlymageClient, SubsumptionClient


class GlycanAPIProcessor(Figure_Postprocessor):
    '''
    Calls GlyLookup, Glymage and GNOme for all glycans in a figure.

    Designed as a postprocess_step: find_objects(figure_semantics) processes all
    glycans in a figure at once, batching GlyLookup, Glymage API calls.

    This finder class needs config details from GlyImageExtractor.ini or GlyImageExtractor.local.ini,
    which are passed as key-value pairs from processjob using the finder method set_context.
    '''

    defaults = {
        'display': 'compact',
    }

    def __init__(self, **kwargs):
        super().__init__(name=kwargs.get('name'), cfgmgr=kwargs.get('cfgmgr'))

        self._display = Config.get_param('display', Config.STR, kwargs, self.defaults)

        # Build clients with class-level default URLs. set_context() overrides
        # these with job-specific values from processjob before the pipeline runs.
        self.glylookup_client = GlyLookupClient()
        self.glymage_client = GlymageClient(display=self._display)
        self.gnome_client = SubsumptionClient()

        self.glymage_dir = None
        self._log = None

    def set_context(self, **kwargs):
        # Resolve glymage_dir: use it directly if provided, otherwise construct
        # from webapp_dir + job_id
        glymage_dir = kwargs.get('glymage_dir')
        
        if not glymage_dir:
            job_id = kwargs.get('job_id')
            webapp_dir = kwargs.get('webapp_dir')
            if not webapp_dir:
                webapp_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'WebApplication')
            if job_id:
                glymage_dir = os.path.join(webapp_dir, 'static', 'files', job_id, 'glymage')

        self.glymage_dir = glymage_dir
        self._log = kwargs.get('log')

        dev_email = kwargs.get('dev_email')
        glylookup_url = kwargs.get('glylookup_url')
        glymage_url = kwargs.get('glymage_url')
        subsumption_url = kwargs.get('subsumption_url')

        def _kw(**kw):
            return {k: v for k, v in kw.items() if v is not None}

        self.glylookup_client = GlyLookupClient(
            **_kw(apiurl=glylookup_url, developer_email=dev_email)
        )
        self.glymage_client = GlymageClient(
            **_kw(apiurl=glymage_url, developer_email=dev_email, display=self._display)
        )
        self.gnome_client = SubsumptionClient(
            **_kw(apiurl=subsumption_url, developer_email=dev_email)
        )

    
    # post-process step - called once for each figure (handles glycans in batches)
    def find_objects(self, figure_semantics, **kwargs):
        self.set_glycan_info(figure_semantics, target_glycan_ids=kwargs.get('target_glycan_ids'))

    def set_glycan_info(self, figure_semantics, target_glycan_ids=None):
        glycans = list(figure_semantics.glycans())
        glylookup_seqs = []
        glymage_jobs = []

        for idx, glycan in enumerate(glycans):
            if target_glycan_ids is not None and glycan.get('GID') not in target_glycan_ids:
                continue
            for key in ('accession', 'WURCS', 'gnomeurl', 'linkexpl', 'glymage_error', 'glymage_status'):
                glycan.unset(key)
            if glycan.has_glycan_errors():
                glycan.unset('IUPAC')
            if not glycan.get('composition_str', ''):
                continue
            if not glycan.get('IUPAC', ''):
                glycan.set('linkexpl', 'Extracted structure using Composition.')
                glymage_jobs.append((idx,
                    self.glymage_client.submit_glymage(
                        seq=glycan.get('composition_str'),
                        orientation='RL',
                    )
                ))
                glycan.set('gnomeurl',
                    self.gnome_client.get_gnome_url(compositionstr=glycan.get('composition_str')))
            else:
                glylookup_seqs.append((idx, glycan.get('IUPAC')))

        if glylookup_seqs:
            for i, result in self.glylookup_client.getmany([t[1] for t in glylookup_seqs]):
                glycan = glycans[glylookup_seqs[i][0]]
                if result.get('accession'):
                    glycan.set('accession', result['accession'])
                    for seq in result.get('sequences', []):
                        if seq['format'] == 'WURCS':
                            glycan.set('WURCS', seq['seq'])
                    glycan.set('gnomeurl',
                        self.gnome_client.get_gnome_url(acc=glycan.get('accession')))
                    glycan.set('linkexpl', 'Extracted successfully using accession')
                    glymage_jobs.append((glylookup_seqs[i][0],
                        self.glymage_client.submit_glymage(
                            seq=glycan.get('IUPAC'),
                            orientation=glycan.get('orientation', 'RL'),
                        )
                    ))
                else:
                    glycan.set('linkexpl', 'Extracted structure using IUPAC.')
                    glymage_jobs.append((glylookup_seqs[i][0],
                        self.glymage_client.submit_glymage(
                            seq=glycan.get('IUPAC'),
                            orientation=glycan.get('orientation', 'RL'),
                        )
                    ))
                    try:
                        glycan.set('gnomeurl',
                            self.gnome_client.get_gnome_url(seq=glycan.get('IUPAC')))
                    except Exception as e:
                        self._write_log(f"Warning: gnome subsumption failed: {e}")

        if glymage_jobs:
            self._download_glymage_batch(glycans, glymage_jobs)

    # glymage download helper
    def _download_glymage_batch(self, glycans, glymage_jobs):
        if not self.glymage_dir:
            msg = "glymage_dir is not set — set_context() requires job_id to be provided"
            for idx, _ in glymage_jobs:
                glycans[idx].set('glymage_error', msg)
                glycans[idx].set('glymage_status', 'DIR_ERROR')
            print(msg, file=sys.stderr)
            return
        try:
            os.makedirs(self.glymage_dir, exist_ok=True)
        except OSError as e:
            msg = f"glymage_dir unavailable ({self.glymage_dir}): {e}"
            for idx, _ in glymage_jobs:
                glycans[idx].set('glymage_error', msg)
                glycans[idx].set('glymage_status', 'DIR_ERROR')
            print(msg, file=sys.stderr)
            self._write_log(msg)
            return

        for j, result in self.glymage_client.retrieve_many(*[t[1] for t in glymage_jobs]):
            glycan = glycans[glymage_jobs[j][0]]
            glymage_error = ', '.join(map(str, result.get('error') or []))
            glyImage_path = result.get('result')
            if glymage_error or not isinstance(glyImage_path, str) or not glyImage_path:
                glycan.set('glymage_error', glymage_error)
                glycan.set('glymage_status', result.get('status', 'ERROR'))
                msg = f"Glymage failed for glycan {glymage_jobs[j][0]}: {glymage_error}"
                print(msg, file=sys.stderr)
                self._write_log(msg)
                continue
            try:
                _, imgfilename = os.path.split(glyImage_path)
                glymage_image = os.path.join(self.glymage_dir, imgfilename)
                glyImage_url = urljoin(self.glymage_client.url(), glyImage_path.lstrip('/'))
                response = requests.get(glyImage_url, timeout=30)
                response.raise_for_status()
                with open(glymage_image, 'wb') as wh:
                    wh.write(response.content)
                glycan.set('glyImage', glymage_image)
                if not glycan.get('linkexpl'):
                    glycan.set('linkexpl', 'Extracted structure.')
            except (requests.RequestException, ValueError, OSError) as e:
                glycan.set('glymage_error', 'Failed to download glymage image')
                glycan.set('glymage_status', 'DOWNLOAD_ERROR')
                print(f'Job no: {j}, Failed to download glymage image: {e}', file=sys.stderr)
                self._write_log('Failed to download glymage image')

    def _write_log(self, msg):
        if self._log is not None:
            self._log.write(msg + '\n')
