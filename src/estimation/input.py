# Contains functions related to reading and writing input yaml files.

# Library imports
import yaml
import numpy as np
import copy

# Local imports.
from src.environment.environment import convert_to_j2000

# Constants
# Template file path.
TEMPLATEPATH = 'src/estimation/input_template.yaml'
INPUTFILENAME = "input.yaml"

# Implemented inputs
TOPKEYS = ['est_properties','env_properties','sc_properties','gs_properties',
           'obs_properties']
CENTBODIES = ["Moon","Mars"]
OBSTYPES = ['one_way_dopp']

# Divider comment written above each top level section when saving input.
# Matches the dividers in input_template.yaml.
SECTIONDIVIDERS = {
    'set_properties': '# ===== SET PROPERTIES =====',
    'est_properties': '# ===== ESTIMATION PROPERTIES =====',
    'env_properties': '# ===== ENVIRONMENT PROPERTIES =====',
    'sc_properties':  '# ===== SPACECRAFT =====',
    'gs_properties':  '# ===== GROUND STATIONS =====',
    'obs_properties': '# ===== OBSERVATIONS PROPERTIES =====',
}



def contains_key ( data, key: str, maxDepth: int= 3 ) -> bool:
    """Checks whether key exists in data or in nested dictionaries within it.

    Args:
        data: Dictionary to search (non-dicts return False).
        key (str): Key to look for.
        maxDepth (int): Number of dictionary layers to search. Defaults to 3.

    Returns:
        bool: True if key is found within maxDepth layers.
    """
    if not isinstance( data, dict ) or maxDepth == 0:
        return False
    if key in data:
        return True
    return any( contains_key( value, key, maxDepth - 1 ) for value in data.values() )

def return_keys( data, maxDepth: int|None= 3 ) -> list[ str ]:
    """Collects nested dictionary keys layer by layer: all first-layer keys,
    then all second-layer keys, and so on.

    Args:
        data: Dictionary to read (non-dicts give no keys).
        maxDepth (int | None): Number of layers to read. None reads all layers.

    Returns:
        list[str]: Keys in file order, each followed by the keys nested under it.

    Examples:
        >>> collect_keys( { "a": { "b": 1, "c": { "d": 2 } }, "e": 3 } )
        ['a', 'b', 'c', 'd', 'e']
        >>> collect_keys( { "a": { "b": 1, "c": { "d": 2 } }, "e": 3 }, maxDepth= 2 )
        ['a', 'b', 'c', 'e']
    """
    keys, layer, depth = [], [ data ], 0

    # Iterates through layers. 
    while layer and ( maxDepth is None or depth < maxDepth ):

        dicts = [ d for d in layer if isinstance( d, dict ) ]
        keys.extend( key for d in dicts for key in d )
        # values become the next layer
        layer = [ value for d in dicts for value in d.values() ]   
        depth += 1

    return keys

def date_to_seconds( date: dict ):
    """Converts a duration given in days, hours and minutes to seconds.

    Args:
        date (dict): Duration with keys 'total_days', 'total_hours' and
            'total_minutes'. The three parts are added together.

    Returns:
        Total duration in seconds.

    Examples:
        >>> date_to_seconds( { 'total_days': 1, 'total_hours': 2, 'total_minutes': 30 } )
        95400
    """
    seconds = (
        24*60**2*date[ 'total_days' ] + 
        60**2*date[ 'total_hours' ] + 
        60*date[ 'total_minutes' ]
    )

    return seconds 

class yamlInput ():

    def __init__(
        self,
        data: dict,
        path: str= '',
    ) -> None: 
        
        self.data = data
        self.path = path    # Path of loaded data. 

        # Loads template (standard) keys into a list. 
        self.templateKeys = self.load_template()
        # Checks keys in loaded data. 
        self.check_keys()
        # Flag for parsed data. 
        self.parsed = False
        

    @classmethod
    def from_file( cls, inputPath: str ):

        # Extract data from file. 
        # NOTE: Should match template file. 
        # TODO: Add check for template keys. 
        with open( inputPath, 'r' ) as file:
            return cls( yaml.safe_load( file ), inputPath )

    @classmethod
    def from_args( cls, inputDict: dict ): pass 

    @classmethod
    def from_empty( cls ): 

        return cls( {} )

    # Check all template keys are present in data.
    def check_keys( self, maxDepth: int= 3 ):
        """Checks that the loaded data contains every top and 2nd level key
        of the template. 

        Args: 
            maxDepth: 

        Raises:
            KeyError: If any template keys are missing from self.data. The message
                lists all missing keys and the file they were loaded from (self.path).
        """

        missing = []

        for key in self.templateKeys:
            if not contains_key( data= self.data, key= key, maxDepth= maxDepth ):
                missing.append( key ) 

        # Raises key error on missing keys. 
        if len( missing ) > 0:
            raise KeyError(
                f'Template keys {missing} not found in loaded data.\n'
                f'From {self.path}'
            )

    # Parse data into useful variables. 
    def parse_data( self ) -> None:         

        # Set properties.
        self.setProperties = self.data[ self.templateKeys[0] ]

        # Estimation properties. 
        self.estPropertiesRaw = self.data[ self.templateKeys[1] ]
        self.estProperties = copy.deepcopy( self.estPropertiesRaw )

        # Convert epoch properties to usable values.
        # (Seconds and seconds since J2000)
        self.estProperties[ 'start_epoch' ] = convert_to_j2000(
            [ *self.estPropertiesRaw[ 'start_date' ].values() ]
        )
        self.estProperties[ 'total_len_s' ] = date_to_seconds( 
            date= self.estProperties[ 'total_len' ]
        )
        

        # Environment properties.
        envProperties = self.data[ self.templateKeys[2] ]
        self.centralBody = envProperties[ 'central_body' ]
        self.envProperties = { key: envProperties[ key ] for key in
            [ 'real_env', 'ref_env' ] }


        # Spacecraft properties.
        scProperties = self.data[ self.templateKeys[3] ]
        # Raw list.
        self.scListRaw = self.load_items( data= scProperties, prefix= 'sc' )
        # Empty parsed list. 
        self.scList = []

        # Converts parsed data to base SI units. 
        for sc in self.scListRaw:
            listItem = copy.deepcopy( sc )

            # Km to m.
            listItem[ 'init_kep_state' ]['sma'] = sc[ 'init_kep_state' ]['sma']*1e3
            listItem[ 'leader_dist' ] = sc[ 'leader_dist' ]*1e3

            # Degrees to radians. 
            listItem[ 'init_kep_state' ][ 'inc' ] = np.deg2rad( 
                sc[ 'init_kep_state' ][ 'inc' ] )
            listItem[ 'init_kep_state' ][ 'arg_pe' ] = np.deg2rad( 
                sc[ 'init_kep_state' ][ 'arg_pe' ] )
            listItem[ 'init_kep_state' ][ 'long_asc' ] = np.deg2rad( 
                sc[ 'init_kep_state' ][ 'long_asc' ] )
            listItem[ 'init_kep_state' ][ 'true_anom' ] = np.deg2rad( 
                sc[ 'init_kep_state' ][ 'true_anom' ] )

            self.scList.append( listItem )


        # Ground station properties. 
        gsProperties = self.data[ self.templateKeys[4] ]
        self.gsList = self.load_items( data= gsProperties, prefix= 'gs' )

        # Observation properties. 
        obsProperties = self.data[ self.templateKeys[5] ]
        self.obsList = self.load_items( data= obsProperties, prefix= 'obs' )
        self.obsMargin = self.data[ self.templateKeys[5] ]['obs_margin']

        # Parsed flag. 
        self.parsed = True

    # Bunch of getter functions for specific parts of input data. 
    def get_set( self ):
        if not self.parsed: self.parse_data()
        return self.setProperties

    def get_estimation( self ):
        if not self.parsed: self.parse_data()

        # Check for valid apriori flag. 
        aprioriFlag = int( self.estProperties[ 'apriori_cov' ] )
        if aprioriFlag != 0 and aprioriFlag != 1 : 
            raise ValueError(
            f'A priori flag invalid: {self.estPropertiesRaw[ 'apriori_cov' ]}'
        )

        return self.estProperties

    def get_environment( self ) -> tuple[ dict, dict ]: 
        if not self.parsed: self.parse_data()
        return self.centralBody, self.envProperties
    
    def get_spacecraft( self ):
        if not self.parsed: self.parse_data()
        return self.scList

    def get_ground_stations( self ):
        if not self.parsed: self.parse_data()
        return self.gsList

    def get_observations( self ):
        if not self.parsed: self.parse_data()
        return self.obsList, self.obsMargin

    def alter_data( 
        self, 
        value, 
        keys: list[ str | dict ],
        create: bool= False ):
        """Sets a value in class data, using a list of keys.
    
        Args:
            keys (list): Keys from the top level down, e.g. [ 'env_properties', 'ref_env', 'step' ].
            value: New value for the last key.
            create (bool): Create missing intermediate dictionaries instead of
                raising KeyError. Defaults to False.
    
        Raises:
            KeyError: If an intermediate key is missing and create is False.
    
        Examples:
            >>> d = { 'env_properties': { 'ref_env': { 'step': 10.0 } } }
            >>> set_nested( d, [ 'env_properties', 'ref_env', 'step' ], 30.0 )
            >>> d
            {'env_properties': {'ref_env': {'step': 30.0}}}
        """

        # TODO: Have to add a check for whether key is in data. 
        """ for item in keys: 
            if isinstance( item, dict ):
                
            else:
                if not contains_key( 
                    data= self.data,
                    key= item 
                    ): raise KeyError(
                        f"Key not in data: got {item}"
                    ) """
 
        current = self.data
        # If second key is dict (Sc, Gs or observations) 
        if isinstance( keys[ 1 ], dict ):
            for dictionary in keys[ 1: ]:     
                assert isinstance( dictionary, dict )
                for key, items in dictionary.items():  # Sweep keys 
                    # Sweeps through values that need to be changed. 
                    for item in items: current[ keys[0] ][ key ][ item ] = value
        else:
            for key in keys[ :-1 ]:         # walk down to the parent of the last key
                if key not in current:
                    if not create:
                        raise KeyError( f"{key!r} not found while following {keys}" )
                    current[ key ] = {}
                current = current[ key ]
            current[ keys[ -1 ] ] = value   # assign at the last level



    def get_template_keys( self ): 
        return self.templateKeys

    # Sweep through variable number items (spacecraft, ground stations and 
    # observables)
    def load_items( 
        self,
        data: dict, 
        prefix: str 
    ) -> list[ dict ]:
        """Collects numbered items from a dictionary loaded from a config file.

        The dictionary must contain a count entry '<prefix>_num' and one entry per
        item, named '<prefix>_1' to '<prefix>_<count>'.

        Args:
            data (dict): Data from loaded yaml file containing count and numbered
                items. e.g. the output of yaml.safe_load.
            prefix (str): Name shared by the count and item keys, e.g. "sc" for
                sc_num, sc_1, sc_2, ...

        Returns:
            list[dict]: The items in numbered order, '<prefix>_1' first.

        Raises:
            KeyError: If '<prefix>_num' or one of the numbered items is missing.

        Examples:
            >>> data = { "sc_num": 2,
            ...          "sc_1": { "name": "rociA" },
            ...          "sc_2": { "name": "rociB" } }
            >>> load_items( data, "sc" )
            [{'name': 'rociA'}, {'name': 'rociB'}]
        """

        count = data[ f'{prefix}_num' ]
        items = []

        for i in range( 1, count + 1 ):
        
            # Key for numbered prefix item. 
            key = f'{prefix}_{i}'
            if key not in data:
                raise KeyError(
                    f'{key} not found in data. Check prefix: {prefix}.'
                )
            # Add to list. 
            items.append( data[ key ] )

        return items
        
    # Load template file. 
    def load_template( self, templatePath: str= TEMPLATEPATH, maxDepth: int= 3 ):
        '''Loads template path and keys. This function should not be accessed outside
        of the class.

        Args:
            templatePath (str): Local path of template file. Defaults to 
                locally defined constant TEMPLATEPATH.
        Returns:
            yaml.safe_load of templatePath file.         
        '''
        with open( templatePath, 'r' ) as file:
            template = yaml.safe_load( file )

        keys = return_keys( data= template, maxDepth= maxDepth )

        return keys

    # Save input data to file. 
    def save_input( self, filePath: str, fileName: str= 'input.yaml' ):
        with open( filePath + fileName, 'w' ) as file:
            for key, section in self.data.items():

                # Writes divider comment, if one is defined for this section.
                divider = SECTIONDIVIDERS.get( key )
                if divider:
                    file.write( divider + '\n' )

                # Dumps this section only, followed by a blank line.
                sectionText = yaml.dump( { key: section }, sort_keys= False )
                file.write( sectionText + '\n' )
