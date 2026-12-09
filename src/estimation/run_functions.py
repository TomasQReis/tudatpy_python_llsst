### File for scripts regarding running specific sets of values. Class for 
# run set is defined here as well as all children. Order of storage should
# always follow results -> day -> set -> run. 


### Library imports
import multiprocessing as mp
import numpy as np
import re
import time
import traceback
import concurrent.futures as futures
import resource 
from datetime import date, datetime
from pathlib import Path


### Tudat Imports
from tudatpy.interface import spice
from tudatpy.dynamics.propagation_setup import dependent_variable
from tudatpy.estimation.observations.observations_processing import \
    observation_parser

### Local imports
from src.bodies.bodies import spacecraft, groundStation, body

from src.estimation.estimator_class import estimatorClass

from src.observations.observation_class import merge_observations
from src.observations.n_way_doppler import oneWayDopplerObservationsClass

from src.environment.harmonics_class import \
    harmonicsClass, pyshtoolsClass, format_rms
from src.environment.environment import environmentClass
from src.environment.moon_environment import moonEnvironment

from src.estimation.analysis import *
from src.estimation.input import \
    yamlInput, OBSTYPES, date_to_seconds, TOPKEYS 

from src.visualization.plotting import generalized_plot_2d


# Constants
MEMORYLOG = 'memory_log.txt'

# File Prefixes
ARCPREFIX = 'arc_'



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

def execute_run( runPath: str, inputPath: str, parameter: list[ str ],
                 runNum: int, value ):

    # Create runClass. 
    run = runClass( 
        inputPath= inputPath,
        runPath= runPath,
        runNum= runNum,
        parameter= parameter,
        value= value,
    )

    startTime = time.process_time()

    try: 
        run.run_single()
        outcome = 1   # Succesful run
    except Exception:
        run.raise_run_failure( startTime= startTime )   # Writes crash log
        outcome = 0

    # This process only ran this one run, so its peak is the run's peak.
    peakMem = resource.getrusage( resource.RUSAGE_SELF ).ru_maxrss / 1e6
    return outcome, time.process_time() - startTime, peakMem

# NOTE: AI MADE
def read_memory_gb() -> tuple[ float, float ]:
    """Returns the current and peak memory of this process in GB (Linux).

    Returns:
        tuple[float, float]: Current resident memory (VmRSS) and peak resident
            memory since the process started (VmHWM).
    """
    values = {}
    with open( '/proc/self/status' ) as file:
        for line in file:
            if line.startswith( ( 'VmRSS:', 'VmHWM:' ) ):
                key, amount, _ = line.split()          # e.g. 'VmRSS:', '2371234', 'kB'
                values[ key[ :-1 ] ] = int( amount ) / 1e6
    return values[ 'VmRSS' ], values[ 'VmHWM' ]

# NOTE: AI MADE
def log_memory( logPath: str, stage: str ) -> None:
    """Appends the current and peak memory of this process to a log file.

    The file is opened and closed on every call, so each line is on disk
    immediately, even if the process is killed afterwards.

    Args:
        logPath (str): Path of the memory log file.
        stage (str): Name of the stage just completed, e.g. 'estimation'.
    """
    current, peak = read_memory_gb()
    with open( logPath, 'a' ) as file:
        file.write( f'{datetime.now():%H:%M:%S}  {stage:<24}{current:8.2f}{peak:8.2f}\n' )


class setClass ():

    def __init__(    
        self,

        # results path
        resultsPath: str,
        # Input file path. 
        inputPath: str,

        # Arguments for forcing number of... 
        setNumForced: int | None    = None

    ) -> None:
        # Paths
        self.resultsPath        = resultsPath 
        self.inputPath          = inputPath    

        # Forced attributes. 
        self.setNumForced = setNumForced
        
        # Run outcome. 0: Failure, 1: Success, 2: Warnings. 
        self.runOutcome = []
        # Run durations. 
        self.runDuration = []
        # Memory usage.
        self.peakMemUsage = []

        # Makes day folder on class creation if it does not exist. 
        self.make_day_folder()

        # Set number to forced. Otherwise reads highest.
        if self.setNumForced : self.setNum = self.setNumForced
        else: self.setNum = self.get_highest_folder( 
            path= self.dayDir, prefix= SETPREFIX )

        # Make set folder.
        self.setPath = self.make_folder( path= self.dayDir, prefix= SETPREFIX, 
                                        number= self.setNum + 1  )

        # Extract input data. 
        self.get_input()

    ### Folder methods. 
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

        # Extracts variable parameter and values. 
        self.parameter = self.setProperties[ 'parameter' ]
        self.paramVals = self.setProperties[ 'param_values' ]

        # Save input data to set folder.
        self.inputData.save_input( filePath= self.setPath )

    ### Identify type of sweep. 
    def run_set( self ): 

            # Selects run type depending on varying parameter. 
            match self.parameter[0]:
                case 'est_properties': 
                    print( 'Estimation properties sweep started.' )
                case 'env_properties': 
                    print( 'Environment properties sweep started.' )
                case 'sc_properties': 
                    print( 'Spacecraft properties sweep started.' )
                case 'gs_properties': 
                    print( 'Ground station properties sweep started.' )
                case 'obs_properties': 
                    print( 'Observation properties sweep started.' )
                case _:
                    raise ValueError(
                        f'Top-level parameter not recognized. Got: {self.parameter[0]}'
                        f'Valid parameters: {TOPKEYS}'
                    )
            self.sweep()

    ### Sweep. 
    def sweep( self ):
        
        # Goes into parameter sweep. 
        ctx = mp.get_context( 'spawn' )
        for i, value in enumerate( self.paramVals, start= 1 ):
            # Progress
            print( f'\n===== Run {i} out of {len( self.paramVals )}. ===== ' )

            runPath = self.make_folder( path= self.setPath, prefix= RUNPREFIX,
                                        number= i )
            try:
                with futures.ProcessPoolExecutor( 
                    max_workers= 1, mp_context= ctx ) as executor:

                    future = executor.submit( execute_run, 
                        runPath= runPath,
                        inputPath= self.inputPath,
                        parameter= self.parameter,
                        value= value,
                        runNum= i
                    )

                    outcome, duration, peakMem = future.result()

            except futures.process.BrokenProcessPool:
                crashFile = f'crash_log_{i}.txt'
                print(f'ERROR: Run {i} killed, likely due to lack of memory.\n')
                print(f'Check {crashFile}')
                # Writes crash log. 
                with open( self.setPath + crashFile, 'w' ) as file:
                    file.write(
                        f'Run killed at {datetime.now():%Y-%m-%d %H:%M:%S}\n'
                        f'Process terminated abruptly.\n'
                        f'Parameter value: {value}'
                    )

                outcome, duration = 0, float( 'nan' )

            self.runOutcome.append( outcome )
            self.runDuration.append( duration )
            self.peakMemUsage.append( peakMem )
            i += 1

        self.save_set_info()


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
                    f'# Duration: {duration} {units}\n'
                    f'# Peak Memory Usage: {self.peakMemUsage[i]} GB\n')
                
            # Write miscellaneous additions. 
            if misc: 
                assert misc is list[ str ]
                for line in misc.splitlines():
                    file.write(f'# {line}\n')




class runClass ( setClass ):# ========================================================
 
    def __init__(    
        self,
        inputPath: str,             # Input file. 
        runPath: str,               # Set path
        parameter: list[ str | dict ],     # Parameter
        runNum: int,
        value, 
    ) -> None:

        # Paths
        self.runPath        = runPath
        self.runNum         = runNum

        # Input
        self.inputData      = input

        # Read input yaml and alter with given value.
        self.inputData = yamlInput.from_file( inputPath )
        self.inputData.alter_data( 
            value= value,
            keys= parameter 
        )
        self.parse_input()

        # Load spice kernels. Necessary for any run. 
        spice.load_standard_kernels()

    def parse_input( self ):

        # Deep copy input data. 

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

    def run_single( self ): 

        self.make_essentials()

        # Simulate reality and observations.
        self.run_reality()
        log_memory( self.memoryLog, 'reality propagated' )
        self.run_observations()
        log_memory( self.memoryLog, 'observations simulated' )

        # Make and run estimator.
        self.make_estimator()
        log_memory( self.memoryLog, 'estimator created' )
        self.run_estimation()
        self.save_run_info()
        log_memory( self.memoryLog, 'estimation done' )

        # Saving.
        self.save_reality()
        self.save_observations()

        # Run analysis.
        self.run_analysis()
        log_memory( self.memoryLog, 'analysis done' )

    
    ### Makers of estimation objects. 
    def make_essentials( self ):

        # Memory log for this run, with a header line.
        self.memoryLog = self.runPath + MEMORYLOG
        with open( self.memoryLog, 'w' ) as file:
            file.write( f"{'time':<10}{'stage':<24}{'RSS GB':>8}{'peak GB':>8}\n" )
        log_memory( self.memoryLog, 'start' )

        # Make objects.
        self.make_spacecraft()
        self.make_ground_stations()
        self.envReal = self.make_environment( envType= 'real_env' )
        self.envRef = self.make_environment( envType= 'ref_env' )
        self.make_observations()
        log_memory( self.memoryLog, 'objects created' )

    def make_spacecraft( self ) -> None:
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
        
    def make_observations( self ) -> None:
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

    def make_environment( self, envType: str ) -> environmentClass:     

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

    def make_estimator( self ) -> None:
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

        # Checks size of design matrix. 
        self.designRows, self.designCols = \
            self.estimator.design_matx_size( observationsList= self.obsList )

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


    ### Crash log. 
    def raise_run_failure( self, startTime: float ):

        crashFile = f'crash_log_{self.runNum}.txt'

        exceptionFile = self.runPath + crashFile
        # Crash log. 
        with open( exceptionFile, 'w' ) as file:
            file.write(f'Run failed at {datetime.now():%Y-%m-%d %H:%M:%S}\n') 
            traceback.print_exc( file= file )

        print( f"Run failed. See {crashFile}.")

    def run_reality( self ):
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

        print('Propagating reality...')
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

    def run_observations( self ):
        print('Simulating observations...')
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
            
    def run_estimation( self, printOutput: bool= False, save: bool= False ): 
        
        print('Performing Estimate...')
        # Estimate 
        # TODO: Make printEstimationOutput, aprioriCov an input for the set / run. 
        self.estimator.make_estimation(
            observationModelSettings= self.obsMerged.observationModelSettings,
            observationCollection= self.obsCollection,
            printEstimationOutput= printOutput,
            aprioriCov= int( self.estimationProperties[ 'apriori_cov' ] ),
            saveDesignMatrix= True,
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

    ### Analysis.         
    def run_analysis( self, corrSymm: bool= True ):

        print('Saving correlation matrix and residuals...')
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
        print('Saving rms analysis and values...')
        self.analysis_rms()
        self.analysis_design_matx( save= False )

    def analysis_design_matx( self, save: bool= False ):

        if save: self.estimator.save_design_matrix( 
            filePath= self.runPath + 'design_matrix.csv' 
            ) 

    def analysis_rms( 
        self,
        save: bool= True,
        plotCompare: bool= True,
        savePlots: bool= True,
        showPlots: bool= False,
        rmsFormat: str= 'dimensionless'
    ):

        # Reference harmonics.
        refHarmonics = harmonicsClass.from_file(
            filePath= self.envProperties[ 'ref_env' ][ 'custom_file' ]
        )
        baselineHarmonics = self.harmonicsReal.from_difference(
            other= refHarmonics
        )

        # Calculates rms per degree for real, estimated and difference.
        realDegrees, realRms = self.harmonicsReal.rms_per_degree()
        estDegrees, estRms = self.harmonicsEstimated.rms_per_degree()
        deltaDegrees, deltaRms = self.harmonicsDelta.rms_per_degree()
        baselineDegrees, baselineRms = baselineHarmonics.rms_per_degree()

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
            baselineRmsPlot, _ = format_rms(
                format= rmsFormat, rms= baselineRms, degrees= baselineRms, 
                refRadius= self.harmonicsEstimated.referenceRadius,
                gravParam= self.harmonicsEstimated.gravityParameter
            )

            yDict = { 'Real Rms': realRmsPlot, 'Estimated Rms': estRmsPlot,
                      'Delta Rms': deltaRmsPlot, 'Baseline Rms': baselineRms }
            xDict = { 'Real Rms': realDegrees, 'Estimated Rms': estDegrees,
                      'Delta Rms': deltaDegrees, 'Baseline Rms': baselineDegrees }
            
            # TODO: Use standard plotting function from visualization. 
            generalized_plot_2d( xVariables= xDict, yVariables= yDict,
                title= 'Harmonic Coefficient Rms Comparison Plot', xAxisLabel= 'Degree',
                yAxisLabel= yLabel, yScale= 'log', save= savePlots, 
                show= showPlots, filePath= self.runPath + 'rms_comparison.png' 
                )

            
    ### Saving. 
    def save_run_info( self ):
        print('Saving run info...')

        # Save shape and size of design matrix. 
        designMatxShape = np.shape( self.estimator.estimationOutput.design_matrix )
        designMatxSize = np.size( self.estimator.estimationOutput.design_matrix )

        with open( self.runPath + 'run_info.txt', "w" ) as file:
            file.write( '===== DESIGN MATRIX =====\n')
            file.write( f'Shape: {designMatxShape}\n' )
            file.write( f'Size: {designMatxSize}\n' )
    
    def save_reality( self ):
        print('Saving reality propagation...')

        # Checks if multiarc
        if self.envReal.arcNumber > 1:
            for arcNum in range( self.envReal.arcNumber ):
                # Make arc directory if one does not exist. 
                arcDir = self.make_folder( 
                    path= self.runPath, prefix= ARCPREFIX, number= arcNum )
                # Save arcwise propagation. 
                self.envReal.save_single_arc_propagation(
                    fileDir= arcDir,
                    arcNum= arcNum
                )
        
        # Saves global propagation to overall run directory. 
        self.envReal.save_global_propagation(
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
        print('Saving observations...')

        # Check if multi-arc. 
        if self.envReal.arcNumber > 1:
            for arcNum in range( self.envReal.arcNumber ):
                # Save per-arc observations. 
                self.obsMerged.save_single_arc_observations(
                    arcDir= self.make_folder( 
                        path= self.runPath, prefix= ARCPREFIX, number= arcNum )
                )

        # Save global observations.
        self.obsMerged.save_global_observations(
            fileDir= self.runPath,
            fileName= OBSERVATIONSFILE
        )

    def save_estimation_results( self ): pass


