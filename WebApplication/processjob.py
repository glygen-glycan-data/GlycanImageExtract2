import fitz, sys, os, cv2,shutil, time, ntpath, json, base64, re, urllib.request
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from PIL import Image
from hashlib import md5
from APIFramework import APIFramework
from BKGlycanExtractor import ImageSearch
from BKGlycanExtractor import Config_Manager, BoundingBox, PDFBoundingBox, CompareBoxes
from BKGlycanExtractor import STANDARD_DPI, PDFHandler, PDFXRefImageFilter, PDFImageSizeFilter, PDFLargeImageSizeFilter
from BKGlycanExtractor import PDFCreator
from BKGlycanExtractor import PMCData, PMCTarFile, PMCFiles
from BKGlycanExtractor.semantics import FigureSemantics
from BKGlycanExtractor.glycansemantics import GlycanAnnotation
from BKGlycanExtractor import GlycanAPIProcessor

import numpy as np
from shutil import copyfile
import copy
import tarfile
from io import BytesIO
import xml.etree.ElementTree as ET
from urllib.parse import urljoin

class MultiImageJob:
    '''
    Generic pipeline class for all types of jobs.
    '''

    # GlyImageExtractor.ini or GlyImageExtractor.local.ini config file 
    _CONFIG_KEYS = {
        "SingleGlycanImage":  "single_image_pipeline",
        "MultipleGlycanImage": "multi_image_pipeline",
    }

    # Job classes that allow to update the default image_search_strategy (Synthetic PDF's do not allow this)
    update_image_search_strategy_allowed = (
        'PDFJob'
    )

    image_search_strategies = (
        'fitz',
        'figcap',
        'hybrid'
    )

    accepted_pipeline_args = {
        "caption",
        "figure_number",
        "figure_label",
        "image_count",
        "page_number",
        "image_number",
        "fig_bbox",
        "pdf_fig_bbox",
        "pdf_fig_width",
        "pdf_fig_height",
        "page_width",
        "page_height",
        "pmid_job",
        "figure_name",
        "status_message",
        "xref",
        "image_source"      # either fitz or figcap - documents what method was used to find each image
    }

    def __init__(self, task_detail, config=None, msg_queue=None):
        self.task_detail = task_detail
        self.id = task_detail.get('id')
        self.msg_queue = msg_queue
        self.config = config or {}
        self.original_file_name = task_detail.get('filename')
        self.submission_type = task_detail.get('submission_type')

        # Base project directory (absolute)
        self.base_dir = os.path.abspath(os.path.dirname(__file__))
        self.workdir = os.path.join(self.base_dir, "static", "files", self.id)

        # Structured input/output directories
        self.input_dir = os.path.join(self.workdir, "input")
        self.output_dir = os.path.join(self.workdir, "output")

        # File paths
        self.input_filepath = os.path.join(self.input_dir, self.original_file_name)
        self.output_filename = f"annotated_{self.original_file_name}"
        self.output_filepath = os.path.join(self.output_dir, self.output_filename)

        self.log_file_path = os.path.splitext(self.output_filepath)[0] + "_log.txt"
        self.json_filepath = os.path.splitext(self.output_filepath)[0] + "_job.json"

        # other directories and path to stores downloaded files
        self.figures_dir = os.path.join(self.workdir, "extracted_figures", "figures")
        self.extracted_images_dir = os.path.join(self.workdir, "extracted_figures", "extracted_images")
        self.images_dir = os.path.join(self.workdir, "extracted_figures", "images")
        self.glymage_dir = os.path.join(self.workdir, "glymage")
        self.create_directories(*{self.figures_dir, self.images_dir, self.extracted_images_dir, self.glymage_dir})

        # Ensure necessary directories exist
        os.makedirs(self.input_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        # Open log file for writing
        self.log_file = open(self.log_file_path, 'w')

        self.job_finished = False
        self.results = []
        self.document_metadata = {}    

        # default pipeline_name is mentioned in each subclass, but the configs file
        # can override the default pipelines (useful for testing).
        # keys in configs file: single_image_pipeline, multi_image_pipeline
        self.pipeline_name = self._validate_pipeline_name()
        self.set_document_metadata(pipeline_name=self.pipeline_name)
        
        self.image_search_strategy = self._resolve_image_search_strategy()
        if self.image_search_strategy is not None:
            self.set_document_metadata(image_search_strategy=self.image_search_strategy)

    # generic/basic methods
    def create_directories(self,*paths):
        for path in paths:
            os.makedirs(path, exist_ok=True)

    def _validate_pipeline_name(self):
        default_pipeline = type(self).pipeline_name
        if not default_pipeline:
            raise ValueError(f"{type(self).__name__} must define pipeline_name")

        # pipeline_type --> SingleGlycanImage or MultiGlycanImage
        pipeline_type = default_pipeline.split("-", 1)[0]
        config_key = self._CONFIG_KEYS.get(pipeline_type)
        if not config_key:
            raise ValueError(f"Unknown pipeline type {pipeline_type!r} on {type(self).__name__}")
        
        # resolution priority: task_details, GlyImageExtractor.ini config and default pipeline (each processor job class has a default)
        name = self.task_detail.get("pipeline_name")
        if not name:
            name = self.config.get(config_key)
        if not name:
            name = default_pipeline
        
        # validate
        if not name.startswith(pipeline_type):
            raise ValueError(
                f"Pipeline {name!r} invalid for {type(self).__name__} "
                f"(expected prefix {pipeline_type!r})"
            )
            
        if name not in Config_Manager().list_pipelines():
            raise ValueError(f"Pipeline {name!r} not defined in configs.ini")
        return name


    def _resolve_image_search_strategy(self):
        # ONLY MEANT FOR PDF BASED JOBS
        # resolution priority for image_search_strategy: task_details, GlyImageExtractor.ini config and default pipeline (each processor job class has a default)
        # but Note that Synthetic pdf job classes will always use 'fitz' (cannot be modified)

        default_strategy = getattr(type(self), 'image_search_strategy', None)
        if default_strategy is None:
            return None

        processor = type(self).__name__
        if processor not in self.update_image_search_strategy_allowed:
            return default_strategy

        strategy = self.task_detail.get('image_search_strategy')
        if not strategy:
            strategy = self.config.get('image_search_strategy')
        if not strategy:
            strategy = default_strategy
        if strategy not in self.image_search_strategies:
            allowed = ", ".join(sorted(self.image_search_strategies))
            raise ValueError(
                f"Image search strategy {strategy!r} is not valid. Allowed: {allowed}"
            )
        return strategy

    def save_image(self,image, path):
        try:
            cv2.imwrite(path, image)
        except Exception as e:
            print(f"Error saving image at {path}: {e}")

    def abs_to_rel(self, abs_path=None):
        """
        Converts absolute path to relative path based on the base directory
        """
        # Debugging: Print the absolute path before conversion
        # print(f"Converting absolute path: {abs_path}")
        if abs_path is None:
            return None

        # Calculate the relative path using the base directory
        rel_path = os.path.relpath(abs_path, self.workdir)

        # Prefix the relative path with './' to match your required format
        final_path = rel_path
        
        # Debugging: Print the relative path after conversion
        # print(f"Converted relative path: {final_path}")
        
        return final_path

    def jobstate(self, state=False):
        """
        This function updates the paths in the JSON data to be relative.
        """
        self.job_finished = state

        if state:
            # Parse the results into JSON data
            data = [json.loads(s) for s in self.results]

            # Convert absolute paths to relative before saving to JSON
            for result in data:
                if 'annotated_image_path' in result:
                    result['annotated_image_path'] = self.abs_to_rel(result['annotated_image_path'])
                if 'image_path' in result:
                    result['image_path'] = self.abs_to_rel(result['image_path'])

                # Check if 'glycans' field exists and update paths inside it
                if 'glycans' in result:
                    for glycan in result['glycans']:
                        if 'extracted_image_path' in glycan:
                            glycan['extracted_image_path'] = self.abs_to_rel(glycan['extracted_image_path'])

                        if 'image_path' in glycan:
                            glycan['image_path'] = self.abs_to_rel(glycan['image_path'])

                        if 'glyImage' in glycan:
                            glycan['glyImage'] = self.abs_to_rel(glycan['glyImage'])

                        # Add more fields if necessary in the glycan object


            # Now propagate the same changes to self.results
            self.results = [json.dumps(result) for result in data] 

            # Write the updated data back to the JSON file
            # Update: sort all the keys in the JSON document
            with open(self.json_filepath, 'w') as f:
                json.dump(data, f, indent=2, sort_keys=True)
            self.log_file.close()
            # print("-------->>>JOB COMPLETED", state)

        return True

    def get_results(self):
        results = [json.loads(s) for s in self.results]
        return sorted(results, key=lambda x: x.get('image_count',0))

    def get_document_metadata(self):
        return self.document_metadata

    def set_document_metadata(self, **kwargs):
        for k, v in kwargs.items():
            if v is not None:
                self.document_metadata[k] = v

    def check_and_create_paths(self,subdirs):
        """Ensure that all specified subdirectories exist under the work directory."""
        for subdir in subdirs:
            path = os.path.join(self.workdir, subdir)
            os.makedirs(path, exist_ok=True)
        return [os.path.join(self.workdir, subdir) for subdir in subdirs]

    def tar_filepath(self, pmid=None):
        if pmid is None:
            raise ValueError("PMID not provided")
        return os.path.join(self.base_dir, "input", self.id, f"PMID-{self.pmid}.tar.gz")

    def input_source_files(self):
        return os.path.join(self.base_dir, "input", self.id)

    def annotate_image(self,figure_semantics):
        """Annotate glycans and save the annotated image."""

        annotated_figures_path = os.path.join(self.workdir, "extracted_figures", "annotated_figures")
        self.create_directories(annotated_figures_path)

        for i, _ in enumerate(figure_semantics.glycans()):
            figure_semantics.annotate_glycans()

        # Save the annotated figure
        semanatic_fig_path = figure_semantics.image_path()
        fig_basename = os.path.basename(semanatic_fig_path)
        annotated_image_path = os.path.join(annotated_figures_path, fig_basename)
        self.save_image(figure_semantics.image(), annotated_image_path)
        figure_semantics.set('annotated_image_path',annotated_image_path)

    def update_status(self,status,state=None):
        if self.msg_queue is None:
            if status:
                print(status)
            return
        msg = dict(id=self.id)
        if state is not None:
            msg['state'] = state
            msg['status'] = ""
        if status is not None:
            msg['status'] = status
        if state is not None or status is not None:
            self.msg_queue.put(msg)

    def update_state(self,state,status=None):
        self.update_status(status=None,state=state)

    @staticmethod
    def get_processor(task_detail,*args,**kwargs):
        processor = task_detail.get('processor')
        if not processor:
            raise ValueError("processor is required")

        job_cls = globals()[task_detail["processor"]]
        return job_cls(task_detail, *args, **kwargs)

    def process_file(self):
        self.jobstate(False)
        self.update_state(APIFramework.RUNNING)

        input_file = os.path.join(self.base_dir, "input", self.id, self.original_file_name)

        try:
            copyfile(input_file, self.input_filepath)
        except FileNotFoundError:
            time.sleep(5)
            copyfile(input_file, self.input_filepath)

        self.log_file.write(f"{self.id}\n{self.output_filepath}\n")
        self.process_figures()
        self.jobstate(True)

    # pipeline methods
    def extract_figures(self) -> list[dict]:
        raise NotImplementedError

    def process_figures(self):
        # STEPS:
        # loop over figures
        # update status message - based on the metadata you have 
        # find glycans
        for figure_data in self.extract_figures():
            image_path = figure_data.pop("image_path", None) 
            if not image_path or not os.path.isfile(image_path):
                self.log_file.write("Warning: skipping figure with no image_path: %s\n" % (figure_data,))
                continue
            status_message = self._status_message(**figure_data)
            self.update_status(status_message)
            self.find_glycans(image_path, **figure_data)

    def _status_message(self, **kwargs):
        if kwargs.get("status_message"):
            return kwargs["status_message"]
        pmid_job = bool(kwargs.get("pmid_job"))
        page_num = kwargs.get("page_number") or 0
        figure_number = kwargs.get("figure_number")
        caption = (kwargs.get("caption") or "").strip()
        image_number = kwargs.get("image_number")
        has_fig_num = (
            figure_number is not None and str(figure_number).strip() != ""
        )
        
        if pmid_job:
            if has_fig_num:
                return f"Processing figure {figure_number}"
            if caption:
                return f"Processing {caption}"
            return "Processing figure"
        if page_num == 0:
            return "Processing image"
        if has_fig_num:
            return f"Processing figure {figure_number}"
        if image_number is not None and page_num != 0:
            return f"Processing image {image_number} from page {page_num}"
        return "Processing figure"

    def glycan_postprocessing(self,figure_semantics):
        """
        Save glycan images and set per-glycan metadata.
        GlyLookup/Glymage/GNOme are handled by GlycanAPIProcessor running as a pipeline postprocess step.
        """

        basename = os.path.basename(figure_semantics.image_path()).rsplit('.', 1)[0]

        for i, gly_semantics in enumerate(figure_semantics.glycans()):
            glycan_image = gly_semantics.get('image')
            extracted_glycan_image = gly_semantics.get('extracted_image',glycan_image)

            if glycan_image is None or glycan_image.size == 0:
                print(f"Skipping glycan {i}: Detected object is missing or empty")
                continue

            image_name = f"{basename}-{i+1}.png"
            # save processed/cleaned extracted image
            image_url = os.path.join(self.images_dir, image_name)
            self.save_image(glycan_image,image_url)

            # save origial extracted imaged
            extracted_image_url = os.path.join(self.extracted_images_dir, image_name)
            self.save_image(extracted_glycan_image,extracted_image_url)

            gly_semantics.set('image_path', image_url)    
            gly_semantics.set('extracted_image_path',extracted_image_url)  
            gly_semantics.set('image_name', image_name)
            gly_semantics.set('fig_glycan_count', i+1)
            # create glycan_id and add it to semnatics - which will also be present in the json file.
            # if PDF is annotated with glycan - the same ID's will be used for annotation
            gid = f"G{figure_semantics.get('image_count')}.{gly_semantics.get('fig_glycan_count', '?')}"
            gly_semantics.set("GID", gid)

    def progress_callback(self,**kwargs):
        if kwargs.get('stage') == "GLYCAN" and kwargs.get('checkpoint') == "DONE":
            nglycan = kwargs.get('nglycan')
            index = kwargs.get('index')
            if index is None or nglycan is None:
                return

            status_message = self._status_message(**kwargs)
            self.update_status(f"{status_message}, analyzed {index}/{nglycan} glycan(s)")

    def _pipeline_config_kwargs(self):
        return {
            'glymage_dir': self.glymage_dir,
            'job_id': self.id,
            'webapp_dir': self.base_dir,
            'log': self.log_file,
            'glylookup_url': self.config.get('glylookup_url'),
            'glymage_url': self.config.get('glymage_url'),
            'subsumption_url': self.config.get('subsumption_url'),
            'dev_email': self.config.get('dev_email'),
        }

    def find_glycans(self, image_path, **kwargs):
        
        config = Config_Manager()
        
        pipeline_kwargs = {
            k: v for k, v in kwargs.items()
            if k in self.accepted_pipeline_args
        }

        # creates a pipeline object, and post-processing step --> GlycanAPIProcessor (handles client API calls - computes 
        # glymage, gnome, etc) and returns figure semnatics info.
        pipeline = config.get_pipeline(self.pipeline_name)
        pipeline.set_context(**self._pipeline_config_kwargs()) # using set_context to provide config details and glymage_dir to GlycanAPIProcessor finder uisng key-values
        figure_semantics = pipeline.run(image_path, self.progress_callback, **pipeline_kwargs)

        # Sort bbox L->R for UI
        sorted_glycans = sorted(
            figure_semantics.glycans(),
            key=lambda g: tuple(g.box().bbox())
        )
        figure_semantics.set_glycans(sorted_glycans)

        nglycan = len(figure_semantics.glycans())

        if nglycan > 0:
            status_message = self._status_message(**kwargs)
            self.update_status(f"{status_message}, postprocessing {nglycan} glycan(s)")

        self.glycan_postprocessing(figure_semantics)
        self.annotate_image(figure_semantics)
        self.results.append(figure_semantics.tojson())

class SingleImageJob(MultiImageJob):
    '''
    Single Image - which has multiple glycans
    '''    
    pipeline_name = 'MultipleGlycanImage-YOLOFinders'

    def extract_figures(self) -> list[dict]:
        return [{'image_path': self.input_filepath, 'status_message': 'Processing image'}]

class SimpleImageJob(SingleImageJob):
    '''
    Single Image - which has a single/simple glycan
    '''
    pipeline_name = 'SingleGlycanImage-YOLOFinders'

class PMIDImageJob(MultiImageJob):

    pipeline_name = 'MultipleGlycanImage-YOLOFinders'

    def __init__(self, task_detail, config = {}, msg_queue = None):
        super().__init__(task_detail, config=config, msg_queue=msg_queue)
        self.pmid = task_detail.get('pmid')

    def extract_figures(self) -> list[dict]:
        '''
        gets PMC figures and metadata (captions, figure_number, citations)
        '''
        # tar_filepath = self.tar_filepath(self.pmid)
        # pmc_api = PMCTarFile(tar_filepath=tar_filepath)

        pmc_api = PMCFiles(self.input_source_files())

        # set citation
        citation = PMCData.citation_details(self.pmid)
        if citation:
            self.set_document_metadata(citation=citation['citation'],pmid=self.pmid)

        return pmc_api.figures_metadata(self.figures_dir, input_dir=self.input_dir)

class PDFJob(MultiImageJob):
    pipeline_name = 'MultipleGlycanImage-YOLOFinders'
    image_search_strategy = 'hybrid'   # default, but possible to update via task_detail or GlyImageExtrator.ini

    def __init__(self, task_detail, config = {}, msg_queue = None):
        super().__init__(task_detail, config=config, msg_queue=msg_queue)

    def extract_figures(self) -> list[dict]:
        strategy = ImageSearch.search_method(self.image_search_strategy)

        metadata = strategy.get_metadata(self.input_filepath, self.figures_dir)
        citation = None
        if self.task_detail.get('pmid'):
            citation = PMCData.citation_details(self.task_detail['pmid'])
        else:
            handler = PDFHandler(self.input_filepath)
            citation = handler.get_citation()
        if citation:
            self.set_document_metadata(citation=citation['citation'],
                                       pmid=citation['pmid'])
        return metadata

class PMIDSyntheticPDFJob(PDFJob):
    pipeline_name = 'MultipleGlycanImage-YOLOFinders'
    image_search_strategy = 'fitz'     # always fitz by default for synthetic pdf's - no one should be able to change it

    def __init__(self, task_detail, config = {}, msg_queue = None):
        super().__init__(task_detail, config=config, msg_queue=msg_queue)
        self.pmid = task_detail.get('pmid')

    def extract_figures(self) -> list[dict]:
        # tar_filepath = self.tar_filepath(self.pmid)
        # pmc_api = PMCTarFile(tar_filepath=tar_filepath)
        pmc_api = PMCFiles(self.input_source_files())

        pmc_figures = list(pmc_api.figures_metadata(self.figures_dir, input_dir=self.input_dir))

        if not pmc_figures:
            return []

        # create PDF - write images and captions, citations to the pdf
        pdfwriter = PDFCreator(self.pmid)
        for fig_data in pmc_figures:
                pdfwriter.add_image(fig_data['image_path'], 
                                    figure_label=fig_data.get("figure_label"),
                                    figure_number=fig_data.get("figure_number"),
                                    caption=fig_data.get("ascii_caption",""))
        pdfwriter.write(self.input_filepath)

        citation = pdfwriter.citation.get('citation')
        self.set_document_metadata(citation=citation,pmid=self.pmid)

        # image_paths are required for glycan pipleine analysis on image
        # synthetic pdfs have images, but we also have the individual images (used during pdf_creator step)
        # so provide the image_paths
        image_path_dict = {f["image_count"]: f["image_path"] for f in pmc_figures}

        strategy = ImageSearch.search_method(self.image_search_strategy)
        metadata = strategy.get_metadata(self.input_filepath, self.figures_dir, image_path_dict=image_path_dict)
        
        # unfortunately, pdfwriter (fitz) makes dealing with unicode details (such as italics) pretty difficult
        # so we clobber with the "good" captions from PMC XML
        for f1,f2 in zip(pmc_figures,metadata):
            for key in ('caption','figure_number','figure_label'):
                if f1.get(key,"") != "":
                    f2[key] = f1[key]
                elif f2.get(key,"") != "":
                    del f2[key]
        return metadata

class SingleImageSyntheticPDFJob(MultiImageJob):
    '''
    Single Image with multiple glycans embedded in a PDF (sythetically created) 
    '''  

    pipeline_name = 'MultipleGlycanImage-YOLOFinders'
    pdf_allow_upscale = True   # multi-glycan: fill the page with the provided glycan figure
    image_search_strategy = 'fitz'     # always fitz by default for synthetic pdf's - no one should be able to change it

    def __init__(self, task_detail, config = {}, msg_queue = None):
        super().__init__(task_detail, config=config, msg_queue=msg_queue)

    def extract_figures(self) -> list[dict]:

        # create PDF - write images to the pdf
        pdfwriter = PDFCreator()
        pdfwriter.add_image(self.input_filepath, allow_upscale=self.pdf_allow_upscale)

        image_path_dict = {1: self.input_filepath}

        pdf_filename = os.path.join(self.input_dir, self.original_file_name.rsplit('.',1)[0] + '.pdf')
        pdfwriter.write(pdf_filename)
        
        strategy = ImageSearch.search_method(self.image_search_strategy)
        metadata = strategy.get_metadata(pdf_filename, self.figures_dir, image_path_dict=image_path_dict)

        return metadata

class SimpleImageSyntheticPDFJob(SingleImageSyntheticPDFJob):
    pipeline_name = 'SingleGlycanImage-YOLOFinders'
    pdf_allow_upscale = False   # single glycan: don't stretch the image that is provided
    image_search_strategy = 'fitz'     # always fitz by default for synthetic pdf's - no one should be able to change it


class ReprocessJob(MultiImageJob):
    '''
    Reprocesses glycans from an existing result JSON (use post-processing steps, no YOLO finders are involved)

    Reads figure/glycan data from a previous job's result JSON, creates a new job and copies all
    associated images into a new job directory, then re-runs GlyLookup and
    Glymage (via GlycanAPIProcessor) and writes a new result JSON - in the designated new job_id location.
    (Note: unlike Reanalyze task, which runs the entire pipeline including YOLO steps, has an opportunity
    to analyze figures and extract glycans, etc, but for this class there are no YOLO steps, so copy all images from old job)

    Accepts either old_job_id (resolved to result JSON automatically) or an explicit result_json_path.

    Parameters
    ----------
    postprocess_steps: list of Figure_Postprocessor instances (e.g. LinkRepair, GlycanAnnotation).
        GlycanAPIProcessor always runs on all glycans regardless of scope (glyomics client API's).

    figure_ids: set of image_count ints (e.g. {1, 3}). Matches the integer image_count field (same number used in GIDs like G1.1).

    glycan_ids: set of GID strings (e.g. {"G1.1", "G3.5"}). Union with figure_ids if both provided.
    '''

    # Keys used only to route/resolve the old job — excluded from submission_detail in output JSON.
    _INTERNAL_TASK_KEYS = {'old_job_id', 'result_json_path'}

    def __init__(self, task_detail, config={}, msg_queue=None, postprocess_steps=None,
                 figure_ids=None, glycan_ids=None):
        if not task_detail.get('id'):
            task_detail['id'] = APIFramework.makeid(None, random=True, length=10)

        # Resolve old job paths before super().__init__() so we can populate filename.
        base_dir = os.path.abspath(os.path.dirname(__file__))
        old_job_id = task_detail.get('old_job_id')
        result_json_path = task_detail.get('result_json_path')

        if old_job_id:
            self.old_workdir = os.path.join(base_dir, 'static', 'files', old_job_id)
            output_dir = os.path.join(self.old_workdir, 'output')
            json_files = [f for f in os.listdir(output_dir) if f.endswith('_job.json')]
            if not json_files:
                raise FileNotFoundError(f"No result JSON found in {output_dir}")
            self.old_result_json = os.path.join(output_dir, json_files[0])
        elif result_json_path:
            self.old_result_json = os.path.abspath(result_json_path)
            # result JSON sits at <workdir>/output/<name>_job.json
            self.old_workdir = os.path.dirname(os.path.dirname(self.old_result_json))
        else:
            raise ValueError("Either old_job_id or result_json_path must be provided in task_detail")

        # Carry over submission details from the old job (filename, submission_type, submission_mode).
        old_results_path = os.path.join(self.old_workdir, 'results.json')
        old_submission_detail = {}
        if os.path.exists(old_results_path):
            with open(old_results_path) as f:
                old_submission_detail = json.load(f).get('submission_detail', {})

        for key in ('filename', 'submission_type', 'submission_mode'):
            if not task_detail.get(key):
                val = old_submission_detail.get(key)
                if val:
                    task_detail[key] = val

        if not task_detail.get('filename'):
            raise ValueError("No filename found in task_detail or old job's submission_detail")

        super().__init__(task_detail, config=config, msg_queue=msg_queue)

        _figure_ids = figure_ids if figure_ids is not None else self.task_detail.get('_figure_ids')
        _glycan_ids = glycan_ids if glycan_ids is not None else self.task_detail.get('_glycan_ids')
        self.figure_ids = set(_figure_ids) if _figure_ids is not None else None
        self.glycan_ids = set(_glycan_ids) if _glycan_ids is not None else None

        self.postprocess_steps = postprocess_steps if postprocess_steps is not None else self._build_postprocess_steps()

        for step in self.postprocess_steps:
            step.set_context(**self._pipeline_config_kwargs())

    # ----- postprocess step builder (webapp path) -----

    def _build_postprocess_steps(self):
        '''Build postprocess_steps from _-prefixed task_detail keys (webapp/API path).
        CMD (reprocess_glycan.py) passes steps explicitly; this is only called when postprocess_steps=None.'''
        td = self.task_detail
        any_category = td.get('_annotate_core_fuc') or td.get('_annotate_glcnac') or td.get('_annotate_sialic')
        return [
            GlycanAnnotation(
                annotate_anomer=td.get('_annotate_anomer', False),
                max_angle_distance=td.get('_max_angle_distance', 22.5),
                annotate_core_fuc=td.get('_annotate_core_fuc', True) if any_category else True,
                annotate_glcnac=td.get('_annotate_glcnac', True)   if any_category else True,
                annotate_sialic=td.get('_annotate_sialic', True)   if any_category else True,
            ),
            GlycanAPIProcessor(display='extended'),
        ]

    # ----- overrides -----

    def _validate_pipeline_name(self):
        # ReprocessJob never calls process_pipeline(), so pipeline_name is unused.
        return None

    def extract_figures(self):
        raise NotImplementedError("ReprocessJob uses reprocess_figures() instead of extract_figures()")

    def process_file(self):
        self.jobstate(False)
        self.update_state(APIFramework.RUNNING)
        self.log_file.write(f"reprocess\n{self.old_result_json} --> {self.json_filepath}\n")
        self._copy_input_files()
        self.reprocess_figures()
        self.jobstate(True)

    def _copy_input_files(self):
        '''Copy all files from the old job's input dir to the new job's input dir.'''
        old_input_dir = os.path.join(self.old_workdir, 'input')
        if not os.path.isdir(old_input_dir):
            return
        for fname in os.listdir(old_input_dir):
            src = os.path.join(old_input_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(self.input_dir, fname))

    # ----- image copying helpers -----

    def _resolve_old_path(self, path):
        if not path:
            return None
        if os.path.isabs(path):
            return path
        return os.path.join(self.old_workdir, path)

    def _copy_to_dir(self, path, dest_dir):
        '''Copy file to dest_dir. Returns new absolute path, or None if source missing.'''
        old_abs = self._resolve_old_path(path)
        if not old_abs or not os.path.isfile(old_abs):
            return None
        new_path = os.path.join(dest_dir, os.path.basename(old_abs))
        shutil.copy2(old_abs, new_path)
        return new_path

    def _copy_figure_images(self, figure_semantics):
        figures_dir = os.path.join(self.workdir, 'extracted_figures', 'figures')
        annotated_dir = os.path.join(self.workdir, 'extracted_figures', 'annotated_figures')
        self.create_directories(figures_dir, annotated_dir)

        new_path = self._copy_to_dir(figure_semantics.get('image_path'), figures_dir)
        if new_path:
            figure_semantics.set('image_path', new_path)

        new_ann = self._copy_to_dir(figure_semantics.get('annotated_image_path'), annotated_dir)
        if new_ann:
            figure_semantics.set('annotated_image_path', new_ann)

    def _copy_glycan_images(self, figure_semantics):
        for gly_semantics in figure_semantics.glycans():
            new_image = self._copy_to_dir(gly_semantics.get('image_path'), self.images_dir)
            if new_image:
                gly_semantics.set('image_path', new_image)

            new_extracted = self._copy_to_dir(gly_semantics.get('extracted_image_path'), self.extracted_images_dir)
            if new_extracted:
                gly_semantics.set('extracted_image_path', new_extracted)

            # Use Glymage API only on the figure (glycan in the figure) which is being reprocessed, for
            # the rest copy over the same glycan glymage images from the old job
            if not self._is_in_scope(figure_semantics, gly_semantics):
                new_gly = self._copy_to_dir(gly_semantics.get('glyImage'), self.glymage_dir)
                if new_gly:
                    gly_semantics.set('glyImage', new_gly)

    def modify_glycans(self, figure_semantics):
        all_glycans = list(figure_semantics.glycans())
        target_glycan_ids = None
        if self.figure_ids is not None or self.glycan_ids is not None:
            target_glycan_ids = {
                g.get('GID') for g in all_glycans
                if self._is_in_scope(figure_semantics, g)
            }

        for step in self.postprocess_steps:
            step.find_objects(figure_semantics, target_glycan_ids=target_glycan_ids)

    def _is_in_scope(self, figure_semantics, glycan_semantics):
        if self.figure_ids is None and self.glycan_ids is None:
            return True
        if self.figure_ids is not None and figure_semantics.get('image_count') in self.figure_ids:
            return True
        if self.glycan_ids is not None and glycan_semantics.get('GID') in self.glycan_ids:
            return True
        return False

    # ----- main reprocess loop -----

    def reprocess_figures(self):
        with open(self.old_result_json) as f:
            figures_data = json.load(f)

        total = len(figures_data)
        for i, figure_data in enumerate(figures_data, start=1):
            figure_semantics = FigureSemantics.from_json_data(figure_data)
            if figure_semantics is None:
                continue

            fig_num = figure_semantics.get('image_count') or i
            nglycan = len(list(figure_semantics.glycans()))
            self.update_status(f"Reprocessing figure {fig_num}, {nglycan} glycan(s)")

            figure_semantics.set('job_id', self.id)

            self._copy_figure_images(figure_semantics)
            # Copy glycan images; glymage is only copied for out-of-scope glycans.
            # In-scope glycans get a fresh glymage download from GlycanAPIProcessor.
            self._copy_glycan_images(figure_semantics)

            self.modify_glycans(figure_semantics)

            self.results.append(figure_semantics.tojson())

