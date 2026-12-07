### File for scripts regarding running specific sets of values. Class for 
# run set is defined here as well as all children. Order of storage should
# always follow results -> day -> set -> run. 


### Library imports
from typing import Sequence

import numpy as np
import re
import time
import traceback
from numpy.typing import NDArray
from itertools import product
from datetime import date, datetime
from pathlib import Path

### Tudat Imports
from tudatpy.interface import spice
from tudatpy.dynamics.propagation_setup import dependent_variable
from tudatpy.estimation.observations.observations_processing import observation_parser

### Local imports
from src.bodies.bodies import spacecraft, groundStation, body

from src.estimation.estimator_class import estimatorClass

from src.observations.observation_class import observationsClass, merge_observations
from src.observations.n_way_doppler import oneWayDopplerObservationsClass

from src.environment.harmonics_class import harmonicsClass, pyshtoolsClass, format_rms
from src.environment.environment import convert_to_date, environmentClass
from src.environment.moon_environment import moonEnvironment

from src.estimation.analysis import *
from src.estimation.input import yamlInput, CENTBODIES, OBSTYPES, INPUTFILENAME,\
    date_to_seconds, TOPKEYS

from src.visualization.plotting import generalized_plot_2d


def match_name_body( names: list[ str ], bodies: list[ body ] ):
    ''' Returns the bodies whose name is in 'names', in the order of 'names'.

    Args:
        names (list[str]): Names of the bodies to find.
        bodies (list[body]): Bodies to search through.

    Returns:
        list[body]: Matching bodies. Names with no match are skipped.

    Raises:
        Warning: If a specific name is not found within bodies list. 
        ValueError: If no body matches any of the names.
    '''

    # Empty list. 
    matchingBodies = []

    # Iterates through both lists. 
    for name in names:
        for body in bodies: 
            if name == body.name: 
                matchingBodies.append( body )
                break
        # Warning if given name is not found in bodies. 
        else: print(
            f'WARNING: Name {name} not found in bodies.'
        )

    # Exception for empty list. 
    if not matchingBodies: raise ValueError(
        f'No bodies with matching names found.\n'
        f'Names: {names}'
    )


    return matchingBodies 
                

class runSet ():

    def __init__(    
        self,

        # results path
        resultsPath: str,
        # Input file path. 
        inputPath: str,

        # Arguments for forcing number of... 
        setNumForced: int | None    = None,
        runNumForced: int | None    = None

    ) -> None:

        # Paths
        self.resultsPath        = resultsPath 
        self.inputPath          = inputPath    

        # Forced attributes. 
        self.setNumForced = setNumForced
        self.runNumForced = runNumForced
        
        # Run outcome. 0: Failure, 1: Success, 2: Warnings. 
        self.runOutcome: list[ int ] = []
        # Run durations. 
        self.runDuration: list[ float ] = []

        # Run info dictionary containing empty flag key list.
        self.runInfo= dict( )
        self.runInfo['flags'] = []
        self.runInfo['observParameters'] = []

        # Makes day folder on class creation if it does not exist. 
        self.make_day_folder()

        # Set number to forced. Otherwise reads highest.
        if self.setNumForced : self.setNum = self.setNumForced
        else: self.setNum = self.get_highest_folder( 
            path= self.dayDir, prefix= SETPREFIX )
            
        # Run number to forced. 
        if self.runNumForced : self.runNum = self.runNumForced
        else: self.runNum = 0

        # Make set folder.
        self.setPath = self.make_folder( path= self.dayDir, prefix= SETPREFIX, 
                                        number= self.setNum + 1  )

        # Extract input data. 
        self.get_input()

        # Load spice kernels. Necessary for any run. 
        spice.load_standard_kernels()

    ### Folder creation and methods. 
    def make_day_folder( self ):
        '''Creates a folder for the current date if one does not exist.'''

        # Creates directory for current day if not existing.
        self.dayDir = self.resultsPath + date.today().strftime( "%Y%m%d" ) + "/"
        Path( self.dayDir ).mkdir( parents= True, exist_ok= True ) 

    def make_folder( self, path:str, prefix: str, number: int ):
        '''Makes folder with input prefix and number in indicated path. 
        Outputs path to folder.
        
        Args:
            path (str): String. Path to create folder in. 
            prefix (str): String. Prefix of folder. Should be 'set_' or 'run_.
            number (int): Integer. Number of folder.
        
        Returns
            String with directory of folder, including / at the end. 
        '''
        # Folder path. 
        outPath = path + prefix + f'{number:03d}/'
        # Create folder.
        Path( outPath ).mkdir( parents= True, exist_ok= True )

        return outPath

    def get_highest_folder( 
        self,
        path: str,
        prefix: str
    ) -> int: 
        '''Gets highest number N of folders named as 'prefixINT' in given path.
        
        Args:
            path (str): String with path where folders are stored.
            prefix (str): String with prefix of numbered folders. '''

        # Defines checking only for directories matching "prefixInt".
        pattern = re.compile( rf"{re.escape( prefix )}(\d+)" )
    
        # Obtains all the numbered values from the directories. 
        numberedFiles = [
            int( match.group( 1 ) )
            for path in Path( path ).iterdir()
            if path.is_dir() and ( match := pattern.fullmatch( path.name ) )
        ]
        # Returns highest. 
        return max(  numberedFiles, default= 0  )


    ### Get input data. 
    def get_input( self ): 

        # Read input file and save to set folder. 
        self.inputData = yamlInput.from_file( inputPath= self.inputPath )

        # Set properties. 
        self.setProperties = self.inputData.get_set()

        # Estimator properties.
        self.estimationProperties = self.inputData.get_estimation()

        # Environment properties.
        self.centralBody, self.envProperties = self.inputData.get_environment()

        # Spacecraft properties.
        self.scPropertiesList = self.inputData.get_spacecraft()

        # Ground station properties. 
        self.gsProperties = self.inputData.get_ground_stations()

        # Observation properties.
        self.obsPropertiesList, self.obsMargin = self.inputData.get_observations()

        # Extracts variable parameter and values. 
        self.parameter = self.setProperties[ 'parameter' ]
        self.paramVals = self.setProperties[ 'param_values' ]

        # Save input data to set folder.
        self.inputData.save_input( filePath= self.setPath )

    ### Make necessary estimation objects. 
    def make_spacecraft( 
            self, 
            varying: bool= False,
            varyingParameter: dict | None = None, 
            value: float= 0.0 
        ) -> None:
        ''' Creates a list of spacecraftClass objects and assigns them to a 
        class attribute. If given True for the 'varying' input, it uses the 
        argument 'value' for the assigned 'varyingParameter' as given in the 
        template input file.

        The spacecraft properties are read from the input data
        (self.inputData.get_spacecraft()). Spacecraft with a leader are set to
        keep the distance 'leader_dist' from the co-orbiting spacecraft.

        Args:  
            varying (bool): If True, replaces 'varyingParameter' with 'value'
                for the spacecraft named in 'varyingSC'. Defaults to False.
            varyingSC (list[str] | None): Names of the spacecraft whose
                parameter is varied. Only used if varying is True. Defaults
                to None (no spacecraft).
            varyingParameter (str): Key of the parameter to vary. Either a key
                of 'init_kep_state' (e.g. 'semi_major_axis') or a top-level
                spacecraft key (e.g. 'mass'). Defaults to ''.
            value (float): New value for 'varyingParameter'. Defaults to 0.0.

        Returns:
            None. The spacecraft are stored in self.scList, in input file order.

        Example:
            Vary the mass of one spacecraft:

            >>> setup.make_spacecraft( varying= True, varyingSC= [ 'rociA' ],
            ...                        varyingParameter= 'mass', value= 120.0 )
            >>> [ sc.name for sc in setup.scList ]
            ['rociA', 'rociB']
        '''

        # Empty list of spacecraft objects. 
        self.scList = []

        # Iterate through list and create spacecraft. 
        # Sweeps through individual spacecraft. 
        for sc in self.scPropertiesList:
            # Applies value if matching spacecraft name.
            # NOTE: Assumes same value is applied to all parameters. 
            if varying:
                assert( varyingParameter is not None )
                # Varying parameter keys will be names of observation.
                if sc[ 'name' ] in varyingParameter.keys():
                    # Matches the desired parameter. 
                    sc[ varyingParameter[ sc['name'] ] ] = value

            scObject =  spacecraft(
                    name= sc[ 'name' ],
                    mass= sc[ 'mass' ],
                    keplerianElems= sc[ 'init_kep_state' ]
                )
            
            # If follower, sets required distance from co-orbiting. 
            if sc[ 'leader' ]: scObject.set_distance_from_co_orbiting(
                distance= sc[ 'leader_dist' ]
            )
            
            self.scList.append( scObject )

    def make_ground_stations( self ) -> None:
        ''' Creates a list of groundStation objects and assigns them to a
        class attribute.

        The ground station properties are read from the input data
        (self.inputData.get_ground_stations()). Each station is defined by its
        'name', its 'parent' body and its Cartesian 'position' on that body.

        Args:
            None.

        Returns:
            None. The ground stations are stored in self.gsList, in input file
            order.

        Example:
            Create the ground stations from the input file:

            >>> setup.make_ground_stations()
            >>> [ gs.name for gs in setup.gsList ]
            ['graz']
        '''

        # Empty list of ground station objects.
        self.gsList = []

        # Iterate and create. 
        for gs in self.gsProperties:
            self.gsList.append( 
                groundStation(
                    name= gs[ 'name' ],
                    parentBody= gs[ 'parent' ],
                    position= gs[ 'position' ]
                )
            )
        
    def make_observations( 
            self,
            varying: bool= False,
            varyingParameter: dict | None= None,
            value: float | None= None,
        ) -> None:
        ''' Creates a list of observation objects and assigns them to a class
        attribute. If given True for the 'varying' input, it uses the argument
        'value' for the assigned 'varyingParameter' as given in the template
        input file.

        The observation properties and the epoch margin are read from the
        input data (self.inputData.get_observations()). The observations are
        linked to the real environment, spacecraft and ground stations. The
        make_spacecraft, make_ground_stations and make_environments methods
        must be called first.

        Args:
            varying (bool): If True, replaces 'varyingParameter' with 'value'
                for the observation named 'varyingObs'. Defaults to False.
            varyingParameter (dict | None): Nested dictionary containing the 
                name of the observation, and the respective parameter within 
                that observation that is being varied.
        Returns:
            None. The observations are stored in self.obsList, in input file
            order.

        Raises:
            ValueError: If an observation 'type' is not in OBSTYPES.

        Example:
            Change the observation interval of one observation:

            >>> setup.make_observations( varying= True, varyingObs= 'sst_1',
            ...                          varyingParameter= 'interval',
            ...                          value= 10.0 )
            >>> [ obs.name for obs in setup.obsList ]
            ['sst_1', 'sst_2', 'dsn_1', 'dsn_2']
        '''

        # Empty list of observations objects.
        self.obsList = []

        # Creates list of all bodies. 
        allBodies = []
        allBodies.extend( self.scList ); allBodies.extend( self.gsList )

        # Sweeps through individual observations. 
        for obs in self.obsPropertiesList:
            # Applies value if matching observation name.
            # NOTE: Assumes same value is applied to all parameters. 
            if varying:
                assert( varyingParameter is not None )
                # Varying parameter keys will be names of observation.
                if obs[ 'name' ] in varyingParameter.keys():
                    # Matches the desired parameter. 
                    obs[ varyingParameter[ obs['name'] ] ] = value

            # Matches observation links with available bodies.
            linkGroup = match_name_body( 
                names= obs[ 'link_ends' ], 
                bodies= allBodies
            ) 

            match obs[ 'type' ]:
                case 'one_way_dopp':
                    obsObject = oneWayDopplerObservationsClass(
                            environmentReal= self.envReal,
                            linkGroups= [linkGroup],
                            intervals= obs[ 'interval' ],
                            noiseSigma= obs[ 'noise_s' ],
                            weightSigma= obs[ 'weight_s' ],
                            countTime= obs[ 'count_time' ],
                            epochMargin= self.obsMargin,
                            name= obs[ 'name' ]
                    )
                    obsObject.initial_setup()
                case _:
                    raise ValueError(
                        f"Observation type not recognized: {obs[' type' ]}\n"
                        f"Should be:{OBSTYPES}"
                    )
            self.obsList.append( obsObject )

    def make_environment(
        self,
        envType: str,
    ) -> environmentClass:     

        # End epoch. 
        self.endEpoch = self.estimationProperties[ 'start_epoch' ] + date_to_seconds(
            date= self.estimationProperties[ 'total_len' ]
        )
        
        # Check central body and match environment creation. 
        match self.centralBody:
            case 'Moon':
                return moonEnvironment(
                    level= self.envProperties[ envType ][ 'level' ],
                    harmonicsMaxDegree= self.envProperties[ envType ][ 'degree' ],
                    simStartEpoch= self.estimationProperties[ 'start_epoch' ],
                    simEndEpoch= self.endEpoch,
                    timeStep= self.envProperties[ envType ][ 'step' ],
                    arcLength= self.envProperties[ envType ][ 'arc_len' ],

                    spacecrafts= self.scList,
                    groundStations= self.gsList,

                    customHarmonicsBool= self.envProperties[ envType ][ 'custom_flag' ],
                    customHarmonicsFile= self.envProperties[ envType ][ 'custom_file' ],

                    skipArcCheck= True
                )
            #case 'Mars': ...
            case _: raise ValueError(
                f"Environment central body not recognized: {self.centralBody}"
            )

    def make_real_environment( 
        self,
        varying: bool= False,
        value: float | None = None 
        ) -> None:

        # Alters property if varying parameter. 
        if varying: self.envProperties[ self.parameter[1] ][ self.parameter[2] ] = value

        # Creates environment. 
        self.envReal = self.make_environment( envType= 'real_env' )

    def make_ref_environment(
        self,
        varying: bool= False,
        value: float | None = None
    ) -> None:

        # Alters property if varying parameter. 
        if varying: self.envProperties[ self.parameter[1] ][ self.parameter[2] ] = value 

        # Creates environment. 
        self.envRef = self.make_environment( envType= 'ref_env' )

    def make_estimator( 
        self,
        varying: bool= False,
        value: int | float | None = None 
        ) -> None:
        ''' Creates an estimatorClass object and assigns it to a class
        attribute. If given True for the 'varying' input, it uses the argument
        'value' for the assigned 'parameter' as given in the template input
        file.

        The estimation properties are read from the input data
        (self.inputData.get_estimation()). The estimator uses the real and
        reference environments, so make_environments() must be called first.

        Args:
            varying (bool): If True, replaces 'parameter' with 'value' in the
                estimation properties. Defaults to False.
            parameter (str | None): Key of the estimation parameter to vary.
                Either 'est_degree', 'max_iters' or 'max_resid'. Only used if
                varying is True. Defaults to None.
            value (int | float | None): New value for 'parameter'. An int for
                'est_degree' and 'max_iters', a float for 'max_resid'. Only
                used if varying is True. Defaults to None.

        Returns:
            None. The estimator is stored in self.estimator.

        Example:
            Limit the estimation to 3 iterations:

            >>> setup.make_estimator( varying= True, parameter= 'max_iters',
            ...                       value= 3 )
            >>> setup.estimator.maximumIterations
            3
        '''

        if varying: self.estimationProperties[ self.parameter[1] ] = value
            
        # Creates estimator object. 
        self.estimator = estimatorClass(
            envReal= self.envReal,
            envRef= self.envRef,

            degreeEstimated= self.estimationProperties[ 'est_degree' ],

            maximumIterations= self.estimationProperties[ 'max_iters' ],
            maximumResidual= self.estimationProperties[ 'max_resid' ]
        )

        # Apply initial state offset. 
        self.estimator.set_initial_state_offset(
            initialStateOffset= self.estimationProperties[ 'state_offset' ]
        )

    # Save set information and outcomes. 
    # TODO: Might be deprecated. 
    def save_set_info(
                self,
                misc: str= (''),
                setInfoFilename: str= SETINFO
            ) -> None:
                '''Writes description of set. Parameters and outcome of each run.
                
                Args:
                    misc (list[str]): OPTIONAL. Additional information.
                    setInfoFilename (str): String. Info file name. Defaults to 'set_info.txt
                ''' 

                # Iterates through run outcomes and list. Assumes same arrangement.
                with open( self.setPath + setInfoFilename, "w" ) as file:
                    file.write( "# ==================== SET OUTCOMES ====================\n")
                    file.write( f'# - Parameter: {self.parameter}\n')
                    
                    # Write run parameters and outcome. 
                    for i, values in enumerate( self.paramVals ):
                        # If large run duration gives info in hours. 
                        # TODO: Give this in proper time units. More readable. 
                        # (But more automatable? Maybe as a separate value)
                        if self.runDuration[i]/60 > 120: 
                            duration = self.runDuration[i] / 60**2
                            units = 'hrs'
                        else: 
                            duration = self.runDuration[i] / 60
                            units = 'mins'

                        # Writes info. 
                        file.write( 
                            f'# - RUN {i + 1}\n'
                            f'# Parameter Value: {values}\n'
                            f'# Outcome: {self.runOutcome[i]}\n'
                            f'# Duration: {duration} {units}\n')
                        
                    # Write miscellaneous additions. 
                    if misc: 
                        assert misc is list[ str ]
                        for line in misc.splitlines():
                            file.write(f'# {line}\n')

    def run_set( self ): 

        # Selects run type depending on varying parameter. 
        match self.parameter[0]:
            case 'est_properties': 
                print( 'Estimation properties sweep started.' )
                self.estimation_sweep()
            case 'env_properties': 
                print( 'Environment properties sweep started.' )
                self.environment_sweep()
            case 'sc_properties': 
                print( 'Spacecraft properties sweep started.' )
                self.spacecraft_sweep()
            case 'gs_properties': 
                print( 'Ground station properties sweep started.' )
                pass
            case 'obs_properties': 
                print( 'Observation properties sweep started.' )
                #self.observation_sweep()
            case _:
                raise ValueError(
                    f'Top-level parameter not recognized. Got: {self.parameter[0]}'
                    f'Valid parameters: {TOPKEYS}'
                )

    ### Sweep options. 
    def estimation_sweep( self ):

        # Creates common elements. 
        self.make_spacecraft()
        self.make_ground_stations()

        # Check if total sim length is parameter. 
        if self.parameter[1] == 'total_len':
            staticEnv = False
        else: 
            staticEnv = True

            self.make_real_environment()
            self.make_ref_environment()
            self.make_observations()

            # Reality propagation and observations are common elements. 
            startTime = time.process_time()
            print('Simulating reality...')
            self.run_reality( save= False )
            print('Simulating observations...')
            self.run_observations( save= False ) 
            realityRuntime = time.process_time() - startTime

        i = 1
        for value in self.paramVals:

            # NOTE: Shitty implementation. 
            match len( self.parameter ):
                case 2: self.estimationProperties[ self.parameter[1] ] = value
                case 3: self.estimationProperties[ 
                    self.parameter[1] ][ self.parameter[2] ] = value
           
            # Progress report. 
            print( f'\n===== Run {i} out of {len( self.paramVals )}. ===== ' )
            i += 1

            # Create run folder.
            self.runPath = self.make_folder( path= self.setPath, prefix= RUNPREFIX,
                                                number= self.runNum + 1)

            # Catch exceptions to run attempts.
            try:
                if not staticEnv:

                    self.make_real_environment()
                    self.make_ref_environment()
                    self.make_observations()
        
                    # Reality propagation and observations are common elements. 
                    startTime = time.process_time()
                    print('Simulating reality...')
                    self.run_reality( save= False )
                    print('Simulating observations...')
                    self.run_observations( save= False ) 
                    # Already included. 
                    realityRuntime = 0.0

                else: 
                    startTime = time.process_time()

                # Create specific estimator. 
                self.make_estimator(
                    varying= True,
                    value= value
                )

                # Estimate. 
                print('Estimating parameters...')
                self.run_estimation( save= True )
                # Save runtime. 
                endTime = time.process_time()

                # Save propagation and observations. 
                self.save_propagation()
                self.save_observations()

                print('Outputting analysis...')
                self.run_analysis()

                # Saves run as success.
                self.runOutcome.append( 1 )
                # End counting and save. 
                self.runDuration.append( 
                    endTime - startTime + realityRuntime )

                self.runNum += 1

            except Exception: 
                # Crash log. 
                self.raise_run_failure( startTime= startTime )

                continue

        # Save set info.
        self.save_set_info()

    def environment_sweep( self ):

        realEnvSweep = True

        # Creates common elements. 
        self.make_spacecraft()
        self.make_ground_stations()

        # Checks if real environment is being swept.
        if self.parameter[1] != 'real_env': 
            realEnvSweep = False
            # Start simulation time for reality propagation. 
            startTime = time.process_time()

            # If not runs reality simulation once. 
            print('Simulating reality...')
            self.make_real_environment()
            self.run_reality( save= False )
            # Along with observations. 
            print('Simulating observations...')
            self.make_observations()
            self.run_observations( save= False )
            # Runtime for reality propagation. 
            realityRuntime = time.process_time() - startTime
            
        else:
            # Else creates reference environment a single time. 
            self.make_ref_environment()

        i = 1
        for value in self.paramVals:
            # Progress report. 
            print( f'\n===== Run {i} out of {len( self.paramVals )}. ===== ' )

            i += 1

            # Create run folder.
            self.runPath = self.make_folder( path= self.setPath, prefix= RUNPREFIX,
                                                number= self.runNum + 1)

            # Reads process start time. 
            startTime = time.process_time()

            try:
                # If sweeping real environment...
                if realEnvSweep:
                    # Creates and runs every time. 
                    self.make_real_environment(
                        varying= True,
                        value= value
                    )
                    print( 'Simulating reality...' )
                    self.run_reality()
                    # Along with observations. 
                    self.make_observations()
                    print( 'Simulating observations...' )
                    self.run_observations()
                    # Creates reference environment every run.
                    self.make_ref_environment()

                    # Zero reality propagation time since already included. 
                    realityRuntime = 0.0
                else:
                    # Else creates ref environment every run. 
                    self.make_ref_environment(
                        varying= True,
                        value= value
                    )

                # Save real propagation and observations. 
                self.save_propagation()
                self.save_observations()    

                # Make estimator.
                self.make_estimator()

                # Run estimation and analysis. 
                print( 'Estimating parameters...' )
                self.run_estimation()
                print( 'Outputting analysis...' )
                self.run_analysis()

                # Saves run as success.
                self.runOutcome.append( 1 )
                # End counting and save. Adds reality propagation time. 
                self.runDuration.append( 
                    time.process_time() - startTime + realityRuntime 
                )

                self.runNum += 1

            except Exception: 
                
                self.raise_run_failure( startTime= startTime )

                continue

        # Save set info on completion. 
        self.save_set_info()

    def spacecraft_sweep( self ):
        # Common elements. 
        self.make_ground_stations()

        i = 1
        for value in self.paramVals:
            # Progress report. 
            print( f'\n===== Run {i} out of {len( self.paramVals )}. ===== ' )

            i += 1

            # Create run folder.
            self.runPath = self.make_folder( path= self.setPath, prefix= RUNPREFIX,
                                                number= self.runNum + 1)

            # Reads process start time. 
            startTime = time.process_time()

            try:

                self.make_spacecraft(
                    varying= True,
                    varyingParameter= self.parameter[1]
                )

                # Make real environment and observations.
                print('Simulating reality...')
                self.make_real_environment()
                self.run_reality()
                # Along with observations. 
                print('Simulating observations...')
                self.make_observations()
                self.run_observations()
                # Make reference environment. 
                self.make_ref_environment()

                # Estimate parameters. 
                self.make_estimator()
                print( 'Estimating parameters...' )
                self.run_estimation()
                # Run analysis. 
                print( 'Outputting analysis...' )
                self.run_analysis()
                
                # Saves run as success.
                self.runOutcome.append( 1 )
                # End counting and save. Adds reality propagation time. 
                self.runDuration.append( 
                    time.process_time() - startTime  
                )

                self.runNum += 1

            except Exception: 
                
                self.raise_run_failure( startTime= startTime )

                continue

        # Save set info on completion. 
        self.save_set_info()

    def set_dependent_variables( 
        self,
        mainSpacecraftName: str,
        centralBodyName: str,
        extraVariables: list[ dependent_variable.SingleDependentVariableSaveSettings ] | None= None ):
        '''Creates list of dependent variables. By default only adds latitude
        and longitude on the central body of the run. Additional variables must
        be fully defined according to tudatpy.dynamics.propagation_setup.dependent_variables.
        
        Args:
            mainSpacecraftName (str): Name of spacecraft to measure lat/lon of.
            centralBodyName (str): Name of central body.
            extraVariables (list[SingleDependentVariableSaveSettings]): List of additional dependent variable settings. 
        '''
        # Dependent variables list.
        self.dependentVariables = [
            dependent_variable.latitude(
                body= mainSpacecraftName,
                central_body= centralBodyName
            ),
            dependent_variable.longitude(
                body= mainSpacecraftName,
                central_body= centralBodyName
            )
        ]
        if extraVariables: self.dependentVariables += extraVariables

    # Separate function for saving crash log. 
    def raise_run_failure( self, startTime: float ):

        crashFile = f'crash_log_{self.runNum+1}.txt'

        exceptionFile = self.setPath + crashFile
        # Crash log. 
        with open( exceptionFile, 'w' ) as file:
            file.write(f'Run failed at {datetime.now():%Y-%m-%d %H:%M:%S}\n') 
            traceback.print_exc( file= file )

        print( f"Run failed. See {crashFile}.")
        # Saves run as failed.
        self.runOutcome.append( 0 )
        # End counting and save. 
        self.runDuration.append( time.process_time() - startTime )

        # Increase run number. 
        self.runNum += 1


    """ def observation_sweep( self ):

        # Make common elements. 
        self.make_spacecraft()
        self.make_ground_stations()
        self.make_environments()
        self.make_estimator()

        # Run common reality.
        self.run_reality()

        for value in self.paramVals:
            # Create run folder.
            self.runPath = self.make_folder( path= self.setPath, prefix= RUNPREFIX,
                                             number= self.runNum + 1)

            # Start counting time. 
            startTime = time.process_time()

            # Make unique observations and estimation objects.
            self.make_observations( 
                varying= True, 
                varyingObs= self.parameter[1],
                varyingParameter= self.parameter[2],
                value= value )
            
            self.run_observations()
            self.run_estimation() """

        
    # TODO: Might be deprecated with use of input yaml. 
    def save_run_info(
        self,
        runInfoFilename: str= RUNINFO,
        misc: str= ('')
    ): 
        runDescription = (
            ' ==================== RUN DESCRIPTION ====================\n'
            ' All units are given in SI base units unless indicated otherwise.\n'
            ' I.e meters, m/s, seconds, etc.\n'
            ' Dates are provided in DD-MM-YYYY and J2000.\n' \
            ' Observation parameters are given with each row corresponding to\n' 
            ' an observable. Columns given as: Name - Interval - Noise Sigma\n'
            ' === TIMELINE ===\n'
            f' Start Date (J2000):      {self.runInfo['startDate']} ({self.runInfo['startEpoch']})\n'
            f' End Date (J2000):        {self.runInfo['endDate']} ({self.runInfo['endEpoch']})\n'
            f' Arc Length:              {self.runInfo['arcLength']/60**2} hrs\n'
            ' === INTEGRATION PARAMETERS ===\n'
            f' Method:                  {self.runInfo['integMethod']}\n'
            f' Integration Time Step:   {self.runInfo['integStep']}\n'
            ' === ESTIMATION PARAMETERS ===\n'
            f' Real Environment:        {self.runInfo['environmentReal']}\n'
            f' - Harmonics Degree:      {self.runInfo['degreeReal']}\n'
            f' Reference Environment:   {self.runInfo['environmentReference']}\n'
            f' - Harmonics Degree:      {self.runInfo['degreeReference']}\n'
            f' State Offset:            {self.runInfo['stateOffset']}\n'
            f' Convergence Limit:       {self.runInfo['convergenceLimit']}\n'
            f' Max Iterations:          {self.runInfo['maxIters']}\n'
            f' Estimated Degree:        {self.runInfo['degreeEstimated']}\n'
            ' === OBSERVATION PARAMETERS ===\n'
        )

         # Iterates through run outcomes and list. Assumes same arrangement.
        with open( self.runPath + runInfoFilename, "w" ) as file:
            # Write description. 
            for line in runDescription.splitlines():
                file.write( f"#{line}\n")

            # Write observation parameters table. 
            for name, values in self.runInfo['observParameters']:
                file.write( f'# {name}: ' )
                np.savetxt( file, [ values ], fmt= ["%10.2f s", "%10.3e"], delimiter= "," )

            # Write flags and values. 
            file.write( ' === FLAGS ===\n' )
            for flag, value in self.runInfo['flags']:
                file.write(f'# -{flag}:{value}\n')

            # Write miscellaneous additions. 
            if misc: 
                assert misc is list[ str ]
                for line in misc.splitlines():
                    file.write(f'# {line}\n')

    def run_reality( self, save: bool= True ):
        ''' Propagates the real environment and saves its states and gravity
        field to the set directory. The real spherical harmonics model is
        assigned to a class attribute.

        If no dependent variables have been set yet, latitude and longitude of
        the first spacecraft (self.scList[0]) over the real environment's
        frame origin body are used, for observation coverage analysis. The
        real environment must already exist, so make_spacecraft(),
        make_ground_stations() and make_environments() must be called first.

        Args:
            None.

        Returns:
            None. The outputs are:
                - self.harmonicsReal: harmonicsClass of the real environment.
                - self.setPath + REALSTATESFILE: propagated real states.
                - self.setPath + REALMAPFILE: gravity anomaly map of the real
                  harmonics.

        Example:
            Propagate the reality of a set:

            >>> runSet.make_spacecraft()
            >>> runSet.make_ground_stations()
            >>> runSet.make_environments()
            >>> runSet.run_reality()
        '''

        # TODO: Make this an input value as well. For now standard dependent
        # variables are latitude and longitude for observation coverage analysis. 
        if not hasattr( self, 'dependentVariables' ):
            self.set_dependent_variables(
                mainSpacecraftName= self.scList[0].name,
                centralBodyName= self.envReal.frameOriginBody
            )

        # Make propagation settings.   
        self.envReal.make_propagation_settings(
            dependentVariables= self.dependentVariables,
            keepEnvironment= True
        )

        # Propagates reality. 
        self.envReal.propagate()
        
        # Creates harmonicsClass from reference harmonics.
        self.harmonicsReal = harmonicsClass.from_environment(
            environment= self.envReal
        )
         
        if save: self.save_propagation() 

    def run_observations( self, save: bool= True ):

        # Merges observations into a single object. 
        self.obsMerged = merge_observations(
            observationList= self.obsList
        )

        
        # Simulates observations and saves observation collection. 
        self.obsCollection = self.obsMerged.simulate_observation()

        # NOTE:: Applies to estimator, not used in observations. 
        # Applies weighing factor to observations. 
        for observation in self.obsList:
            if observation.weightSigma > 0.0:
                # Sets weight from attribute.
                self.obsCollection.set_constant_weight(
                    weight= 1 / ( observation.weightSigma ** 2 ),
                    observation_parser= observation_parser(
                        link_ends= observation.linkEndIds
                    )
                )

        if save: self.save_observations()
            
    def run_estimation( self, printOutput: bool= False, save: bool= False ): 

        # Estimate 
        # TODO: Make printEstimationOutput, aprioriCov an input for the set / run. 
        self.estimator.make_estimation(
            observationModelSettings= self.obsMerged.observationModelSettings,
            observationCollection= self.obsCollection,
            printEstimationOutput= printOutput,
            aprioriCov= False,
            kaulaParam= 10**-5
        )
        self.harmonicsEstimated = harmonicsClass.from_estimator(
            estimator= self.estimator
        )
        # Save estimated harmonics. 
        self.harmonicsEstimated.save_coefficients(
            fileDir= self.runPath,
            fileName= ESTIMATEFILE
        )

        if save: self.estimator.save_estimation_object( 
            filePath= self.runPath + 'estimation_output' )
        
    def run_analysis( self, corrSymm: bool= True ):

        # Save correlation matrix. 
        self.estimator.save_estimation_analysis(
            fileDir= self.runPath,
            obsList= self.obsList,
            errFile= ERRFILE,
            resFile= RESIDFILE,
            corrFile= CORRMATXFILE,
            corrSymm= corrSymm
        )

        # Obtain difference between estimated and real harmonics.
        self.harmonicsDelta = self.harmonicsReal.from_difference(
            other= self.harmonicsEstimated
        )
        
        # Convert to pyshHarmonics
        pyshEstimated = pyshtoolsClass.from_harmonicsClass( self.harmonicsEstimated )
        pyshDelta     = pyshtoolsClass.from_harmonicsClass( self.harmonicsDelta )

        # Plot and save estimated gravity anomaly. 
        # NOTE: Extends the degree to improve resolution. 
        pyshEstimated.plot_gravity_anomaly( 
            title= "Estimated Gravity Anomaly", show= False,
            save= True, fileDir= self.runPath, fileName= ESTIMATEMAPFILE )
        # Plot and save gravity anomaly error.
        pyshDelta.plot_gravity_anomaly(
            title= "Gravity Anomaly Error", show= False,
            save= True, fileDir= self.runPath, fileName= ERRORMAPFILE,
            keepDegree= True )


        ### TODO: This sucks, needs to be done via input file. 
        if self.estimator.envReal.arcNumber > 1: multiArc = True
        else: multiArc = False
        ###

        # Saves analysis plots. 
        analysis = analysisLibrary( runDir= self.runPath )
        analysis.load_propagation( realStatesPath= self.runPath + REALSTATESFILE,
                                   multiArc= multiArc )
        analysis.plot_observation_density( title= "Observation Density", 
            degreeSlice= self.estimator.harmonicsDegreeEstimated + 20, save= True)
        analysis.load_correlation( corrFile= CORRMATXFILE, corrSymm= corrSymm )
        analysis.plot_correlation( title= 'Correlation Matrix', save= True )

        # TODO: Isolate from run_analysis. 
        # TODO: Atomize run_analysis. 
        self.rms_analysis()

    def rms_analysis( 
        self,
        save: bool= True,
        plotCompare: bool= True,
        savePlots: bool= True,
        showPlots: bool= False,
        rmsFormat: str= 'dimensionless'
    ):

        # Calculates rms per degree for real, estimated and difference.
        realDegrees, realRms = self.harmonicsReal.rms_per_degree()
        estDegrees, estRms = self.harmonicsEstimated.rms_per_degree()
        deltaDegrees, deltaRms = self.harmonicsDelta.rms_per_degree()

        # Formats other rms arrays to match size. 
        estRmsFmtd = np.zeros( len( realDegrees ) )
        deltaRmsFmtd = np.zeros( len( realDegrees ) )
        estRmsFmtd[ :len(estDegrees) ] = estRms
        deltaRmsFmtd[ :len(deltaDegrees) ] = deltaRms

        # Stacks such that each column matches...
        rmsArr = np.column_stack( 
            [ realDegrees, realRms, estRmsFmtd, deltaRmsFmtd ] )

        # Formatting and headers. 
        fmt = [ "%8i", "%26.17e", "%26.17e", "%26.17e" ]
        names = [ 'degree', 'real_rms', 'estimated_rms', 'delta_rms' ]
        widths = [ 3, 26, 26, 26 ]
        header = ','.join(
            f"{name:>{width}}" for name, width in zip( names, widths )
        )

        # Saves.
        if save: np.savetxt(
            fname= self.runPath + RMSFILE,
            X= rmsArr,
            fmt= fmt,
            header= header
        )

        # Plot comparison.
        if plotCompare: 
            realRmsPlot, yLabel = format_rms( 
                format= rmsFormat, rms= realRms, degrees= realDegrees, 
                refRadius= self.harmonicsReal.referenceRadius,
                gravParam= self.harmonicsReal.gravityParameter
            )
            estRmsPlot, _ = format_rms( 
                format= rmsFormat, rms= estRms, degrees= estDegrees, 
                refRadius= self.harmonicsEstimated.referenceRadius,
                gravParam= self.harmonicsEstimated.gravityParameter
            ) 
            # NOTE: Will need to change if grav parameter also estimated. 
            deltaRmsPlot, _ = format_rms( 
                format= rmsFormat, rms= deltaRms, degrees= deltaDegrees, 
                refRadius= self.harmonicsEstimated.referenceRadius,
                gravParam= self.harmonicsEstimated.gravityParameter
            )
            yDict = { 'Real Rms': realRmsPlot, 'Estimated Rms': estRmsPlot,
                      'Delta Rms': deltaRmsPlot }
            xDict = { 'Real Rms': realDegrees, 'Estimated Rms': estDegrees,
                      'Delta Rms': deltaDegrees }
            
            # TODO: Use standard plotting function from visualization. 
            generalized_plot_2d( xVariables= xDict, yVariables= yDict,
                title= 'Rms Comparison Plot', xAxisLabel= 'Degree',
                yAxisLabel= yLabel, yScale= 'log', save= savePlots, 
                show= showPlots, filePath= self.runPath + 'rms_comparison.png' 
                )
            

    ### Saving methods for simulation results.
    def save_propagation( self ):

        # Saves reality propagation to overall run directory. 
        self.envReal.save_propagation(
            fileDir= self.runPath,
            fileName= REALSTATESFILE
        )
        # Convert to pysh harmonics and save.
        pyshReal = pyshtoolsClass.from_harmonicsClass( self.harmonicsReal )
        pyshReal.plot_gravity_anomaly( 
            title= "Real Gravity Anomaly", show= False, save= True, 
            fileDir= self.runPath, fileName= REALMAPFILE 
        )

    def save_observations( self ):
        # Save observation values. 
        self.obsMerged.save_observations(
            fileDir= self.runPath,
            fileName= OBSERVATIONSFILE
        )

    def save_estimation_results( self ): pass 

 

""" 
class noiseSet ( runSet ):
    
    def __init__(
        self, 
        setParamsList: list[dict], 
        resultsPath: str = 'results/', 
        forceSetNum: bool = False, 
        setNumForced: int = 0, 
        forceRunNum: bool = False, 
        runNumForced: int = 0
        ) -> None:
        '''Class for sets of instrument noise estimates. Set parameter list
        must be a list of dictionaries whose keys are observation types and values 
        the noise sigmas.
        
        Args:
            resultsPath (str): String with path of overall results folder. 
            setParamsList (list[dict]): List of dictionary set parameters. 
            Should be formatted such that each dictionary's keys are the noise
            types and values the noise sigmas to be used for that specific combination.

        '''

        super().__init__(setParamsList, resultsPath, forceSetNum, setNumForced, 
                         forceRunNum, runNumForced)

    def run_common( self, **kwargs ) -> None: 

        # Only required to propagate reality once. 
        self.run_reality()

    def run_single(
        self, 
        parameters, 
        initialStateOffset: NDArray= np.zeros(6),
        maxIterations: int= 10,
        estimatedDegree: int= 10,

        **kwargs
    ) -> None:
        '''Single run for observation noise estimate set. Parameters here
        correspond to a dictionary whose keys are the observation types and
        values their noise sigma.'''

        # Requires computing observations on each new run. 
        self.run_observations( observationClasses= self.observationsList,
                               observationDict= parameters )

        self.run_estimation( initialStateOffset= initialStateOffset,
                             maxIterations= maxIterations,
                             estimationDegree= self.estimatedDegree )

        self.run_analysis( fullCorrMatx= 0 )


class simTimeSet ( runSet ):

    def __init__(
        self, 
        setParamsList: list[dict], 
        resultsPath: str = 'results/', 
        forceSetNum: bool = False, 
        setNumForced: int = 0, 
        forceRunNum: bool = False, 
        runNumForced: int = 0
        ) -> None:
        '''Class for set of estimates using different total simulation time.
        setParamsList should be given as a list of dictionaries, each of which
        has a single key and value attributed to it. 
        
        Args:
            resultsPath (str): String with path of overall results folder. 
            setParamsList (list[dict]): List of dictionary set parameters. 
            Should be formatted such that each dictionary has a single key and
            whose only value is the simulation duration in seconds.
        '''

        super().__init__(setParamsList, resultsPath, forceSetNum, setNumForced, 
                            forceRunNum, runNumForced)

    # No common items. 
    def run_single( 
        self, 
        parameters, 
        initialStateOffset: NDArray= np.zeros(6),
        maxIterations: int= 10,
        estimatedDegree: int= 10,
        observationsDict: dict= {'sst_range':0.0,'dsn_doppler':0.0},
        
        **kwargs ):

        # Sets new values for simulation time. 
        assert isinstance( parameters, dict )
        self.estimator.set_simulation_time( simTime= float( *parameters.values() ) )

        

        self.run_reality()

        self.run_observations( observationClasses= self.observationsList,
                               observationDict= observationsDict )
        
        self.run_estimation( initialStateOffset= initialStateOffset,
                             maxIterations= maxIterations,
                             estimationDegree= estimatedDegree )

        self.run_analysis( fullCorrMatx= 0 )


class degreeSet ( runSet ): pass

 """