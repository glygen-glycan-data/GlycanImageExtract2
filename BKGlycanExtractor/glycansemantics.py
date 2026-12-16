"""
class for generating data for IUPAC.
"""
from .finder import Finder
from .glycanannotator import Config
from .model_evaluator import GlycanCompare
from .object_filters import ObjectFilter, MinConfidence

from collections import defaultdict, deque
import sys
import math

class Glycan_Base(Finder):
    finder_class = 'Glycan_Semantics'
    
    def __init__(self,params):
        self.label_type = params.get('label_type')

    def get_label(self,obj):
        iupac = obj.IUPAC()
        if iupac is not None and iupac.strip() != "":
            obj.set('IUPAC',iupac)
        compstr = obj.compstr()
        if compstr is not None and compstr.strip() != "":
            obj.set('composition_str',compstr)
        obj.set('orientation', obj.glycan_orientation())

        if self.label_type == 'iupac':
            return obj.get('IUPAC',"")
        elif self.label_type == 'composition':
            return obj.get('composition_str',"")
        return None

    # add other metadata and lgging details about the glycan
    def add_metadata(self, obj):
        # if obj.has_glycan_errors():
        # 
        #     obj.set('glycan_errors', obj.glycan_errors())
        #     obj.set('log', obj.get_logs())  # maybe keep only glycan errors or logs in the json - currently there are some else checks 
        # obj.set('orientation', obj.glycan_orientation())
        pass

    def semantic_compare(self,**kwargs):
        return GlycanCompare(**kwargs)

# TODO create two different class for IUPAC AND COMPOSITION - not like this 
# defaults = {
#         'label_type': 'composition'
#     }
# TODO - move iupac() implementation from semnatics.py to this place and set iupac, composition and other
# details here 

class YOLO_Glycan(Glycan_Base):

    defaults = {
        'label_type': 'none',
    }

    def __init__(self,**kwargs):
        params = dict(
           label_type = Config.get_param('label_type', Config.STR, kwargs, self.defaults),
        )
        super().__init__(params)

    def get_confidence(self,obj):
        '''
        Returns the min confidence values after all finders are executed.
        '''
        return min(
            [mono.confidence() for mono in obj.monos() if mono.confidence() is not None] +
            ([obj.root().confidence()] if obj.root() and obj.root().confidence() is not None else []) +
            [link.confidence() for link in obj.all_links() if link.confidence() is not None],
            default=1.1  # or any appropriate fallback confidence
        )

    def log_errors(self,obj):
        obj.do_sanity_checks()

    def find_objects(self, obj):
        # IUPAC and composition are set via Glycan_Base class, when get_label function is used

        self.add_metadata(obj)
        label = self.get_label(obj)
        self.log_errors(obj)

        if obj.has_glycan_errors():
            return []

        if label:    
            obj.set('classlabel',label)
            obj.set('center',obj.center())     # helps for proximity
            obj.set('confidence', self.get_confidence(obj))
            return [ obj ]
        return []

    def find_boxes(self):
        pass


class Known_Glycan(Glycan_Base): 
    defaults = {
        'label_type': 'composition'
    }

    def __init__(self,**kwargs):
        params = dict(
           label_type = Config.get_param('label_type', Config.STR, kwargs, self.defaults),
        )
        super().__init__(params)

    def find_objects(self, obj):
        obj.set('classlabel',self.get_label(obj))
        obj.set('center',obj.box().center())     # helps for proximity
        return [ obj ]
        
    def find_boxes(self):
        pass

class Figure_Postprocessor(Finder):
    
    def __init__(self,**kwargs):
        super().__init__(name=kwargs.get('name'),
                         cfgmgr=kwargs.get('cfgmgr'))
        
    def set_results(self, figure_semantics, accepted, rejected):
        figure_semantics.set_glycans(accepted, rejected)

    def find_objects(self, obj, **kwargs):
        obj_list = obj.glycans()
        obj_list.sort(key=lambda o: -o.get('confidence',0.0))
        accepted, rejected = self.filter_objects(obj_list)
        self.set_results(obj, accepted, rejected)

class GlycanModifierFilter(ObjectFilter):
    def recompute_iupac(self, glycan):
        glycan.unset('IUPAC')
        glycan.unset('composition_str')
        glycan.reset_glycan_errors()
        YOLO_Glycan().find_objects(glycan)

    @staticmethod
    def _select_glycans(all_glycans, target_glycan_ids):
        if target_glycan_ids is None:
            return all_glycans
        return [g for g in all_glycans if g.get('GID') in target_glycan_ids]

class GlycanOrientationFilter(GlycanModifierFilter):
    def __init__(self, mode="ERROR", cutoff=5, majority=0.75):
        assert mode in ("ERROR","CORRECT")
        self.mode = mode
        self.cutoff = cutoff
        self.majority = majority

    def filter(self, glycans):
        freq = defaultdict(int)
        for glycan in glycans:
            if not glycan.has_glycan_errors() and \
                glycan.get('IUPAC',""):            
                    orientation = glycan.get('orientation')
                    if orientation is not None:
                        freq[orientation] += 1
        
        total = sum(freq.values())
        if total <= self.cutoff:
            # do nothing
            return glycans, []
        maxor = max(freq, key=freq.get, default=None)
        if freq[maxor]/total < self.majority:
            # do nothing
            return glycans, []

        # use the majority orientation to flag or correct 
        # glycans likely to be misoriented
        for i,glycan in enumerate(glycans):
            if not glycan.has_glycan_errors() and \
                glycan.get('IUPAC',""):
                    if glycan.get('orientation') != maxor:
                        if self.mode == "ERROR":
                            glycan.add_glycan_error(f"Orientation mismatch: {glycan.get('orientation')} vs majority {maxor}")
                        elif self.mode == "CORRECT":
                            glycan.log(f"setting correct orientation from {glycan.get('orientation')} to {maxor}")
                            # potentially, change the redend and allow the 
                            # IUPAC computation to fix the orientation
                            # and call self.recompute_iupac(glycan) to 
                            # update all derived results.
                            glycan.set('orientation',maxor)
        return glycans, []

class LinkGeometryHelper():
    '''
    Shared geometry helper for bond-angle-to-carbon mapping and glycan classification.

    Owns:
      - Orientation-dependent angle-to-carbon maps (BT/TB/RL/LR)
      - Nearest-carbon matching with configurable tolerance
      - Per-glycan special/standard classification (_classify_glycan)

    max_angle_distance: tolerance in degrees for nearest-angle matching
        (default 22.5 = half of the 45-degree step between entries).

    Straight carbons (C2, C4, C8) require the angle to fall within max_angle_distance.
    Diagonal carbons (C3, C6) absorb any remaining angle not claimed by a straight carbon.
    '''

    # degree --> notation (these are orientation dependent)
    _ANGLE_TO_CARBON = {
        'RL': [(270, 2), (225, 3), (180, 4), (135, 6), (90, 8)],
        'LR': [(90, 2), (45, 3), (0, 4), (315, 6), (270, 8)],
        'BT': [(180, 2), (135, 3), (90, 4), (45, 6), (0, 8)],
        'TB': [(0, 2), (315, 3), (270, 4), (225, 6), (180, 8)],
    }

    def __init__(self, max_angle_distance=22.5):
        self.max_angle_distance = max_angle_distance

    def _get_angle_map(self, glycan):
        orientation = glycan.get('orientation', 'BT')
        return self._ANGLE_TO_CARBON[orientation]

    def _bond_angle(self, parent_mono, child_mono):
        px, py = parent_mono.center()
        cx, cy = child_mono.center()
        dx, dy = cx - px, cy - py
        return math.degrees(math.atan2(-dy, dx)) % 360

    def _angular_distance(self, a, b):
        diff = abs(a - b) % 360
        return min(diff, 360 - diff)

    def _nearest_carbon(self, angle_deg, angle_map):
        # Straight/perpendicular carbons (C2, C4, C8) are mostly drawn consistently along
        # page axes, so a tight tolerance value to accomodate slight
        # deviations is appropriate (i.e max_angle_distance)
        for center, carbon in angle_map:
            if carbon in (2, 4, 8):
                if self._angular_distance(angle_deg, center) <= self.max_angle_distance:
                    return carbon
        # Diagonal carbons (C3, C6) are drawn loosely across manuscripts.
        # Anything not claimed by a straight carbon goes to the nearest diagonal.
        diagonals = [(center, carbon) for center, carbon in angle_map if carbon in (3, 6)]
        if not diagonals:
            return None
        return min(diagonals, key=lambda x: self._angular_distance(angle_deg, x[0]))[1]

    # ----------- glycan structure helpers ----------------

    @staticmethod
    def _is_n_glycan(glycan, root_id, mono_map):
        '''Returns True if this glycan has the N-glycan core structure:
        GlcNAc(root) --> GlcNAc --> Man --> at least 2 Man children (man fork).'''
        if mono_map[root_id].symbol() != 'GlcNAc':
            return False
        second_glcnac_id = None
        for link in glycan.mono_links(root_id):
            child_id = link.to_id()
            if mono_map[child_id].symbol() != 'Fuc':
                second_glcnac_id = child_id
                break

        if second_glcnac_id is None or mono_map[second_glcnac_id].symbol() != 'GlcNAc':
            return False
        
        core_man_id = None
        for link in glycan.mono_links(second_glcnac_id):
            child_id = link.to_id()
            if mono_map[child_id].symbol() == 'Man':
                core_man_id = child_id
                break

        if core_man_id is None:
            return False
        
        man_fork_count = sum(
            1 for link in glycan.mono_links(core_man_id)
            if mono_map[link.to_id()].symbol() == 'Man'
        )
        return man_fork_count >= 2

    def _find_antenna_base(self, glycan, root_id):
        '''Returns the ID of the first non-root mono with > 1 outgoing links (the branching Man),
        or None if no such node exists.'''
        for mid in glycan.iter_bfs(root_id):
            if mid != root_id and len(glycan.mono_links(mid)) > 1:
                return mid
        return None

    # -----------Glycan classification methods----------------
    def _check_core_fuc(self, glycan, root_id, mono_map):
        angle_map = self._get_angle_map(glycan)
        for link in glycan.mono_links(root_id):
            child_mono = mono_map.get(link.to_id())
            if child_mono is None or child_mono.symbol() != 'Fuc':
                continue
            bond_angle = link.get('bond_angle')
            if bond_angle is None:
                continue
            carbon = self._nearest_carbon(bond_angle, angle_map)
            if carbon in (3, 6):
                return True
        return False

    @staticmethod
    def _is_special_carbon(symbol, carbon):
        '''Returns True if this antenna mono + carbon combination is geometrically special.
        NeuAc/NeuGc should only be tested at terminal nodes; function callers enforce that constraint.'''
        if symbol == 'GlcNAc':
            return carbon in (2, 8)
        if symbol in ('NeuAc', 'NeuGc'):
            return carbon in (3, 6)
        return False

    def _check_antenna(self, glycan, root_id, mono_map):
        '''Returns a set of reason keywords documenting if there are any special links in the antenna
        Possible keywords: 'antenna_glcnac', 'terminal_sialic'.'''
        angle_map = self._get_angle_map(glycan)
        antenna_base_id = self._find_antenna_base(glycan, root_id)
        if antenna_base_id is None:
            return set()
        reasons = set()
        queue = deque([antenna_base_id])
        visited = {root_id, antenna_base_id}
        while queue:
            parent_id = queue.popleft()
            for link in glycan.mono_links(parent_id):
                child_id = link.to_id()
                if child_id in visited:
                    continue
                visited.add(child_id)
                queue.append(child_id)
                child_mono = mono_map.get(child_id)
                if child_mono is None:
                    continue
                child_symbol = child_mono.symbol()
                # NeuAc/NeuGc only qualify as special when terminal (no further children)
                if child_symbol in ('NeuAc', 'NeuGc') and glycan.mono_links(child_id):
                    continue
                bond_angle = link.get('bond_angle')
                if bond_angle is None:
                    continue
                carbon = self._nearest_carbon(bond_angle, angle_map)
                if carbon is not None:
                    if child_symbol == 'GlcNAc' and carbon in (2, 8):
                        reasons.add('antenna_glcnac')
                    elif child_symbol in ('NeuAc', 'NeuGc') and carbon in (3, 6):
                        reasons.add('terminal_sialic')
        return reasons

    def _classify_glycan(self, glycan, root_id, mono_map):
        '''Returns a list of reason keywords explaining why the glycan is special.
        An empty list means standard. Possible keywords: 'core_fuc', 'antenna_glcnac', 'terminal_sialic'.'''
        reasons = []
        if self._check_core_fuc(glycan, root_id, mono_map):
            reasons.append('core_fuc')
        reasons.extend(sorted(self._check_antenna(glycan, root_id, mono_map)))
        return reasons

class GlycanAnnotationFilter(GlycanModifierFilter):
    '''
    Annotates directed links with parent_bond (carbon number) and
    anomer on child monos, then recomputes IUPAC.

    - Idea is to annotate links (which are special/angled) with carbon numbers and optionally add
    anomers to these special links.
    - Various carbon number annotation options are present, by default all the special links will
    be annotated with carbon numbers, or you can choose what type of special links should get carbon no's.
    - Optionally, all the links can be numbered, (if the 'special_only' flag is False. Default is True)
    - Anomers are optional (default is False). If used, anomers will be added to link's that have a carbon number.

    Flags:
      annotate_core_fuc  (default True):  include core Fuc (if special links are found)
      annotate_glcnac    (default True):  include antenna GlcNAc (if special links are found)
      annotate_sialic    (default True):  include NeuAc/NeuGc (if special links are found)
      annotate_anomer    (default False): set anomer on child monos of annotated links
      special_only       (default True):  per-link special-only mode (annotate only special links. False flag will annotate all links)
    '''

    def __init__(self, annotate_core_fuc = True, annotate_glcnac = True, annotate_sialic = True,
                 annotate_anomer = False, special_only = True, max_angle_distance = 22.5, **kwargs):
        self._geometry = LinkGeometryHelper(max_angle_distance=max_angle_distance)
        self.annotate_core_fuc = annotate_core_fuc
        self.annotate_glcnac = annotate_glcnac
        self.annotate_sialic = annotate_sialic
        self.annotate_anomer = annotate_anomer
        self.special_only = special_only
        
    # -------Per-link classification helpers-------

    def _is_special_link_by_carbon(self, parent_id, root_id, child_symbol, carbon):
        '''Returns True if this directed link qualifies as special under the active categories.
        Core Fuc (parent==root) is special only when diagonal (C3/C6).
        Non-root Fuc is never special regardless of carbon.'''
        if carbon is None:
            return False
        if child_symbol == 'Fuc':
            return self.annotate_core_fuc and parent_id == root_id and carbon in (3, 6)
        if child_symbol == 'GlcNAc':
            return self.annotate_glcnac and carbon in (2, 8)
        if child_symbol in ('NeuAc', 'NeuGc'):
            return self.annotate_sialic and carbon in (3, 6)
        return False

    @staticmethod
    def _special_anomer(child_symbol):
        '''Returns the anomer for a child mono that received a carbon number.'''
        if child_symbol in ('Fuc', 'NeuAc', 'NeuGc'):
            return 'a'
        if child_symbol == 'GlcNAc':
            return 'b'
        return None

    def _annotate_special_links(self, glycan, root_id, mono_map, angle_map):
        '''Annotate only special links:
          - Core Fuc: direct children of root only.
          - GlcNAc/NeuAc/NeuGc: antenna subtree only (after the branching Man).
          - NeuAc/NeuGc: additionally restricted to terminal nodes (no children).
        Skips any link where bond_angle is not stored on the directed link.'''
        # --- Core Fuc (direct root children only) ---
        if self.annotate_core_fuc:
            for link in glycan.mono_links(root_id):
                child_mono = mono_map.get(link.to_id())
                if child_mono is None or child_mono.symbol() != 'Fuc':
                    continue
                bond_angle = link.get('bond_angle')
                if bond_angle is None:
                    continue
                carbon = self._geometry._nearest_carbon(bond_angle, angle_map)
                if carbon in (3, 6):
                    link.set('parent_bond', carbon)
                    if self.annotate_anomer:
                        child_mono.set('anomer', 'a')
        # --- Antenna: GlcNAc and sialic acid (NeuAc/NeuGc at terminals only) ---
        antenna_base_id = self._geometry._find_antenna_base(glycan, root_id)
        if antenna_base_id is None:
            return
        queue = deque([antenna_base_id])
        visited = {root_id, antenna_base_id}
        while queue:
            parent_id = queue.popleft()
            for link in glycan.mono_links(parent_id):
                child_id = link.to_id()
                if child_id in visited:
                    continue
                visited.add(child_id)
                queue.append(child_id)
                child_mono = mono_map.get(child_id)
                if child_mono is None:
                    continue
                child_symbol = child_mono.symbol()
                # NeuAc/NeuGc only qualify when terminal (last element of the arm)
                if child_symbol in ('NeuAc', 'NeuGc') and glycan.mono_links(child_id):
                    continue
                bond_angle = link.get('bond_angle')
                if bond_angle is None:
                    continue
                carbon = self._geometry._nearest_carbon(bond_angle, angle_map)
                if not self._is_special_link_by_carbon(parent_id, root_id, child_symbol, carbon):
                    continue
                link.set('parent_bond', carbon)
                if self.annotate_anomer:
                    anomer = self._special_anomer(child_symbol)
                    if anomer is not None:
                        child_mono.set('anomer', anomer)

    # ---All-links annotation helpers (used by special_only=False path) - if everything needs an annotation in the future---

    def _assign_carbon_from_bond_angles(self, glycan, angle_map):
        for parent_mono in glycan.monos():
            for link in parent_mono.links():
                bond_angle = link.get('bond_angle')
                if bond_angle is None:
                    continue
                carbon = self._geometry._nearest_carbon(bond_angle, angle_map)
                if carbon is not None:
                    link.set('parent_bond', carbon)

    def _assign_anomers(self, glycan, root_id, mono_map):
        for mono in glycan.monos():
            mono.set('anomer', 'b')
        for link in glycan.mono_links(root_id):
            child = mono_map.get(link.to_id())
            if child is not None and child.symbol() == 'Fuc':
                child.set('anomer', 'a')
        core_man_id = None
        for mid in glycan.iter_bfs(root_id):
            mono = mono_map.get(mid)
            if mono is not None and mono.symbol() == 'Man':
                if len(list(glycan.mono_links(mid))) >= 2:
                    core_man_id = mid
                    break
        if core_man_id is not None:
            for desc_mono, _ in glycan.iter_dfs(core_man_id):
                if desc_mono.symbol() in ('Man', 'NeuAc', 'NeuGc'):
                    desc_mono.set('anomer', 'a')

    # Handles annotations for each glycan based on helper methods from this class
    def _annotate_glycans(self, glycans):
        '''Annotate a list of glycans according to current flags.
        Relies on GlycanClassifier having already set glycan_type; skips unclassified glycans.'''
        for glycan in glycans:
            if glycan.has_glycan_errors() or not glycan.get('IUPAC') or not glycan.has_root():
                continue
            glycan_type = glycan.get('glycan_type')
            if glycan_type is None:
                continue
            if self.special_only and glycan_type != 'special':
                continue
            root_id = glycan.root().mono_id()
            mono_map = {m.id(): m for m in glycan.monos()}
            angle_map = self._geometry._get_angle_map(glycan)
            if self.special_only:
                self._annotate_special_links(glycan, root_id, mono_map, angle_map)
            else:
                self._assign_carbon_from_bond_angles(glycan, angle_map)
                if self.annotate_anomer:
                    self._assign_anomers(glycan, root_id, mono_map)
            self.recompute_iupac(glycan)
    
    # --------- main filter method -----------------
    def filter(self, glycans, target_glycan_ids=None):
        scope = self._select_glycans(glycans, target_glycan_ids) if target_glycan_ids is not None else glycans
        self._annotate_glycans(scope)
        return glycans, []

class GlycanMinConfidence(Figure_Postprocessor):
    filters = [ MinConfidence(0.5) ]

class GlycanOrientation(Figure_Postprocessor):
    filters = [ GlycanOrientationFilter(mode="ERROR") ]

class GlycanClassifier(Figure_Postprocessor):
    '''
    Figure_Postprocessor that classifies each glycan in a figure as
    'special' or 'standard' using bond-angle geometry (determined while working on glycan steps), 
    then stores the counts on the figure semantics. No IUPAC modification is performed.

    Classification rules (same as GlycanAnnotationFilter):
      Core Fuc (direct child of root) at diagonal (C3/C6)  --> special
      Antenna GlcNAc at perpendicular (C2/C8)              --> special
      Antenna NeuAc / NeuGc at diagonal (C3/C6)            --> special
      All other glycans                                    --> standard

    Per-glycan: glycan.set('glycan_type', 'special' or 'standard')
    Per-figure: figure_semantics.set('special_glycan_count', N)
                figure_semantics.set('standard_glycan_count', M)

    special_glycan_cutoff - if no. of glycans in the figure are above the cutoff, then consider the
    figure as special, or if total_glycan < cutoff and special >= standard -->special figure
    '''

    def __init__(self, max_angle_distance=22.5, special_glycan_cutoff=5, **kwargs):
        super().__init__(**kwargs)
        self._geometry = LinkGeometryHelper(max_angle_distance=max_angle_distance)
        self._special_glycan_cutoff = int(Config.get_param(
            'special_glycan_cutoff', Config.INT, kwargs, {'special_glycan_cutoff': special_glycan_cutoff}
        ))

    def find_objects(self, figure_semantics, **kwargs):
        special = 0
        all_glycans = list(figure_semantics.glycans())
        
        # records the count of special links among all glycan collectively.
        # Note: a glycan might have more than one special link, so the counts below
        # are inflated and their total >= total glycans.
        reason_counts = {'core_fuc': 0, 'antenna_glcnac': 0, 'terminal_sialic': 0}
        for glycan in all_glycans:
            # if errors or IUPAC couldnt be computed - glycan is considered standard
            if glycan.has_glycan_errors() or not glycan.get('IUPAC') or not glycan.has_root():
                glycan.set('glycan_type', 'standard')
                continue

            root_id = glycan.root().mono_id()
            mono_map = {m.id(): m for m in glycan.monos()}
            # Validate that it is a N-glycan before checking for special link cases
            if not LinkGeometryHelper._is_n_glycan(glycan, root_id, mono_map):
                glycan.set('glycan_type', 'standard')
                continue

            # For special glycan, record a list of reasons for why the glycan is special and add it to
            # the semantics...eg. [core_fuc, antenna_glcnac, terminal_sialic]
            reasons = self._geometry._classify_glycan(glycan, root_id, mono_map)
            if reasons:
                glycan.set('glycan_type', 'special')
                glycan.set('glycan_type_info', reasons)
                special += 1
                for r in reasons:
                    reason_counts[r] += 1
            else:
                glycan.set('glycan_type', 'standard')
        total = len(all_glycans)
        standard = total - special
        if total:
            figure_semantics.set('special_glycan_count', special)
            figure_semantics.set('standard_glycan_count', standard)
            figure_semantics.set('core_fuc_count', reason_counts['core_fuc'])
            figure_semantics.set('antenna_glcnac_count', reason_counts['antenna_glcnac'])
            figure_semantics.set('terminal_sialic_count', reason_counts['terminal_sialic'])

            # boolean to mark the entire figure as special or not.
            # if no. of glycans in the figure are above the cutoff, then consider the
            # figure as special, or if total_glycan < cutoff and special >= standard --> special figure
            is_special = (special >= self._special_glycan_cutoff or
                          (total < self._special_glycan_cutoff and special > 0 and special >= standard))
        else:
            is_special = False
        figure_semantics.set('is_special_figure', is_special)

class GlycanAnnotation(Figure_Postprocessor):
    def __init__(self, annotate_core_fuc = True, annotate_glcnac = True, annotate_sialic = True,
                 annotate_anomer = False, special_only = True, max_angle_distance = 22.5, **kwargs):
        super().__init__(**kwargs)
        
        self.filters = [GlycanAnnotationFilter(annotate_core_fuc = annotate_core_fuc,
            annotate_glcnac = annotate_glcnac, annotate_sialic = annotate_sialic,
            annotate_anomer = annotate_anomer, special_only = special_only,
            max_angle_distance = max_angle_distance, 
        )]

    def find_objects(self, figure_semantics, **kwargs):
        all_glycans = list(figure_semantics.glycans())
        target_glycan_ids = kwargs.get('target_glycan_ids')
        for f in self.filters:
            f.filter(all_glycans, target_glycan_ids=target_glycan_ids)
