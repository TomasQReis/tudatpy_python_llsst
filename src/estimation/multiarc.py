### Local imports.
from src.auxiliary.file_structure import *
from src.observations.observation_class import *
from src.auxiliary.memory import *
from src.environment.environment import *

from src.observations.n_way_doppler import \
    oneWayDopplerObservationsClass

from src.environment.moon_environment import moonEnvironment
from src.estimation.input import yamlInput, date_to_seconds, OBSTYPES
from src.bodies.bodies import spacecraft, groundStation
from src.environment.harmonics_class import harmonicsClass, pyshtoolsClass


### Tudat Imports.
from tudatpy.interface import spice
from tudatpy.estimation.estimation_analysis import \
    EstimationInput, estimation_convergence_checker, Estimator, \
    EstimationOutput
from tudatpy.dynamics.parameters_setup import \
    create_parameter_set, initial_states, \
    spherical_harmonics_c_coefficients, spherical_harmonics_s_coefficients, \
    EstimatableParameterSettings
from tudatpy.dynamics.parameters import \
    EstimatableParameterSet
    
from tudatpy.dynamics.propagation import SingleArcSimulationResults

from tudatpy.estimation.observations.observations_processing import \
    observation_parser
from tudatpy.util import result2array 


### Library imports. 
import os
import resource
import multiprocessing as mp
import concurrent.futures as futures
import numpy as np
import shutil
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

### Multiprocessing functions. 
def exe_arcwise_estimate(
    inputData: yamlInput,
    runDir: str,
    arc: int,
    iteration: int
    ) -> tuple[ int, float ]: 
    """Runs the arc-wise estimate of one arc in its own process.

    Returns:
        tuple[int, float]: Arc number and peak memory of the arc process in GB.
    """

    arcDir = make_folder( path= runDir, prefix= ARCPREFIX, number= arc )

    arcEstimator = singleArcEstimator( inputData, arcDir, runDir )
    arcEstimator.run_arc_estimate( iteration= iteration )

    procMemUsage = resource.getrusage( resource.RUSAGE_SELF ).ru_maxrss / 1e6

    return arc, procMemUsage

def exe_arcwise_normal_eqs(
    inputData: yamlInput,
    runDir: str,
    arc: int,
    iteration: int
) -> tuple[ int, float ]: 
    """Runs the arc-wise estimate of one arc in its own process.

    Returns:
        tuple[int, float]: Arc number and peak memory of the arc process in GB.
    """

    arcDir = make_folder( path= runDir, prefix= ARCPREFIX, number= arc )

    # Why creating new arc here??? 
    # Just read off files from previous estimation step.
    arcEstimator = singleArcEstimator( inputData, arcDir, runDir )
    arcEstimator.run_arc_normal_eqs( iteration= iteration )

    procMemUsage = resource.getrusage( resource.RUSAGE_SELF ).ru_maxrss / 1e6

    return arc, procMemUsage

### Auxiliary functions. 
def get_arc_bounds( arcDir: str ):

    return np.loadtxt( fname= arcDir + ARCBOUNDS )

def get_state_param_num( spacecrafts: list[ spacecraft ] ) -> int:

    return int( len( spacecrafts ) * 6 )

def est_harms_filename( iteration: int ):
    return ESTHARMONICS + f'{iteration:03d}.csv'

def get_coefficient_index ( degree: int ):
    """For a tudat-concatenated harmonics coefficient list, returns the index
    of the passed degree harmonics coefficient, including all orders. NOTE: Assumes
    an order-up-to-degree coefficient list. (I.e maxDegree = maxOrder).

    Args:
    - degree (int): Degree of desired harmonic coefficients. """
    # Coefficient max indices. 
    cosIdx = int( ( (degree - 1) * (degree + 4) ) / 2 )
    sinIdx = int( ( degree**2 + degree - 2) / 2 )

    return cosIdx, sinIdx
# NOTE: Partially AI MADE
def log_arcwise_parameters( 
    filePath: str, 
    iteration: int, 
    arcParameters: np.ndarray,
    fmt: str = "%26.17e" 
    ) -> None:
    """Appends one iteration's arc-wise estimate as a single row.

    The first call creates the file with a header giving the array shape.
    Each row: iteration number, then the arc states flattened row by row
    (arc 1 states, arc 2 states, ...).

    Args:
        filePath (str): Path of the parameters file.
        iteration (int): Estimation iteration number.
        arcStates (np.ndarray): Estimated arcwise parameters.
        fmt (str): Format of parameter values. Defaults to "%26.17e" (exact float64).
    """
    arcParams = np.asarray( arcParameters, dtype= float )
    newFile = not Path( filePath ).exists()

    with open( filePath, "a" ) as file:
        if newFile:
            file.write( f"# shape: { np.size( arcParameters ) } \n" )
            file.write( "# Iterations per row of arc parameters: \n" )
        row = np.concatenate( ( [ iteration ], arcParameters ) )
        np.savetxt( file, [ row ], fmt= [ "%5d" ] + [ fmt ] * arcParams.size, 
                    delimiter= "," )

def log_residuals_and_cost( 
    filePath: str, 
    iteration: int, 
    estimateOutput: EstimationOutput | None= None,
    estimateInput: EstimationInput | None= None,
    columnNames: list[ str ]= [ "iter", "nRes", "sumResSq", "cost" ],
    fmt: str = "%26.17e",
    resSumSqrd: float | None= None,
    resNum: int | None = None,
    cost: float | None= None
    ) -> None:

    newFile = not Path( filePath ).exists()

    # Residuals from current iteration. 
    if not resSumSqrd: 
        assert isinstance( estimateOutput, EstimationOutput )
        residual    = estimateOutput.final_residuals
        resNum      = np.size( residual )
        resSumSqrd  = np.sum( residual ** 2 )
        # Weight matrix. 
    if not cost:
        assert isinstance( estimateInput, EstimationInput )
        weight      = estimateInput.weight_matrix_diagonal
        # Cost function. 
        cost = 0.5 * np.sum( weight * residual ** 2 )


    columnFmts  = [ "%5d", "%10d", fmt, fmt ]
    
    with open( filePath, "a" ) as file:
        # Writes header aligned with the columns.
        if newFile:
            # Column widths from the formats; first column loses one character to '#'.
            widths = [ len( colFmt % 0 ) for colFmt in columnFmts ]
            widths[ 0 ] -= 1
            header = ",".join( name.rjust( width ) for name, width in zip( 
                columnNames, widths ) )
            file.write( "#" + header + "\n" )
        # Creates concatenated saved row. 
        row = [ iteration, resNum, resSumSqrd, cost ]
        np.savetxt( file, [ row ], fmt= [ "%5d", "%10d", fmt , fmt ], 
                    delimiter= "," )
# NOTE: Partially AI MADE
def load_last_arcwise_estimate( 
    arcDir: str, 
    fileName: str 
    ) -> NDArray:

    """Reads the last row of an arc's per-iteration results. 

    Args:
        arcDir (str): Path of the arc's result file.
        fileName (str): Name of the file of specific results. 

    Returns:
        tuple[int, np.ndarray]: Iteration number and arc states,
            shape (number of arcs, state columns).
    """
    data = np.loadtxt( 
        arcDir + fileName, delimiter= ",", comments= "#", ndmin= 2 )
    lastRow = data[ -1 ]

    return lastRow[ 1: ] #TODO: Generalize to not only state arc params. 

### Check functions. 
def check_arc_sweep( runDir: str, startArc: int, endArc: int ):

    if endArc < 0: raise ValueError(
        f'End arc smaller than zero: got {endArc}'
    )
    if startArc < 0: raise ValueError(
        f'Start arc smaller than zero: got {startArc}'
    )
    if endArc < startArc:
        raise ValueError(
            'End arc is before starting arc: \n' \
            f'startArc: {startArc} --- endArc:{endArc}'
        )
    if endArc > get_highest_folder( path= runDir, prefix= ARCPREFIX ):
        raise ValueError(
            'End arc is larger than available arcs.\n' \
            f'endArc:{endArc} -- largest arc:{get_highest_folder( 
                path= runDir, prefix= ARCPREFIX ) }'
        )

def check_convergence( 
    maxItersNoChange: int,
    itersNoChange: int,
    minResidual: float,
    currentResidual: float,
    oldResidual: float,
    ) -> tuple[ bool, int ]:

    # True flag if residual below minimum.
    if currentResidual <= minResidual: 
        print( f'Residuals under limit: {currentResidual} < {minResidual}')
        return True, itersNoChange
    # Check for no residual improvement. 
    if currentResidual >= oldResidual: 
        # Returns true flag if above limit. 
        if itersNoChange >= maxItersNoChange: 
            print(f'Maximum iterations with no improvement reached.')
            return True, itersNoChange
        # Returns false and increases iterations with no change by one. 
        else: return False, itersNoChange + 1
    
    return False, itersNoChange



# =============================================================================

class multiArcEstimator( ): # =================================================

    def __init__(
        self, 
        inputData: yamlInput,
        dayDir: str,
        runDir: str | None= None,   
        zerothEstimate: bool= True            
    ) -> None: 

        spice.load_standard_kernels()

        if zerothEstimate:
            # If no run dir given make new one and...
            self.runDir = make_folder(
                path= dayDir,
                prefix= MULTIARCRUN,
                number= get_highest_folder(
                    path= dayDir,
                    prefix= MULTIARCRUN
                ) + 1
            )
            # Use argument input yaml.
            self.inputData = inputData
        elif not zerothEstimate: 
            if runDir is None:
                raise ValueError(
                    f"Inputs must use an existing previous estimate.\n"
                    f"Got false zerothEstimate and {runDir} runDir."
                )
            # If existing run is given, use input file in run Dir. 
            self.inputData = yamlInput.from_file(
                inputPath= runDir + INPUTYAML
            )
            self.runDir = runDir
            
        # zerothEstimate flag.
        self.zeroEst = zerothEstimate

        self.parse_input()

        self.runLog = self.runDir + MEMORYLOG

        self.noiseRng = None
    
    def parse_input( self ):

        # Estimator properties.
        self.estimationProperties = self.inputData.get_estimation()
        self.maxIterations        = self.estimationProperties['max_iters']
        self.minResidualChange    = self.estimationProperties['max_resid']

        # Environment properties.
        self.centralBody, envProperties = self.inputData.get_environment()
        self.envRealProperties = envProperties['real_env']
        self.envRefProperties  = envProperties['ref_env']

        # Spacecraft properties.
        self.scPropertiesList = self.inputData.get_spacecraft()
        # Ground station properties. 
        self.gsProperties = self.inputData.get_ground_stations()
        # Observation properties.
        self.obsPropertiesList, self.obsMargin = self.inputData.get_observations()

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

    def make_environment( 
        self, 
        envProperties: dict, 
        envType: str,
        arcDir: str | None = None,
        iteration: int= 0 ) -> environmentClass:
        """Creates an environment for the central body from the input properties.

        Sets self.endEpoch to start_epoch + total_len, then builds the
        environment matching self.centralBody, using the settings stored
        under envType in env_properties of the input yaml.

        Args:
            envType: Key of the environment settings in env_properties.
                Valid values (from the input template):
                - 'real_env': the "reality" environment, used to generate
                    the true states and simulated observations.
                - 'ref_env': the reference environment, used as the
                    estimation model.

        Returns:
            The created environment (e.g. moonEnvironment for 'Moon').

        Raises:
            ValueError: If the central body is not supported.
        """

        # Make spacecraft and ground stations. 
        self.make_spacecraft()
        self.make_ground_stations()

        # Acceleration noise false by default. 
        accNoise = False

        match envType:
            case 'global': 
                arcLength = envProperties[ 'arc_len' ]
                startEpoch  = self.estimationProperties[ 'start_epoch' ]
                endEpoch    = self.estimationProperties[ 
                    'start_epoch' ] + date_to_seconds( 
                        date= self.estimationProperties[ 'total_len' ]
                        )
                keepEnv = True
                customHarmonicsFile = envProperties[ 'custom_file' ]
            case 'arc': 
                assert arcDir is not None
                arcLength   = 0.0
                startEpoch, endEpoch = get_arc_bounds( arcDir= arcDir )
                keepEnv = False
                # Uses previous iteration's estimate. 000 is reference. 
                customHarmonicsFile = \
                    self.runDir + ITERATIONHISTORY + est_harms_filename( 
                        iteration - 1 ) 
            case _:
                raise ValueError(
                    f'envType not recognized. Must be "global" or "arc". Got: {envType}'
                )
        
        # Check central body and match environment creation. 
        match self.centralBody:
            case 'Moon':
                env = moonEnvironment(
                    level= envProperties[ 'level' ],
                    harmonicsMaxDegree= envProperties[ 'degree' ],
                    simStartEpoch= startEpoch,
                    simEndEpoch= endEpoch,
                    timeStep= envProperties[ 'step' ],
                    arcLength= arcLength,

                    spacecrafts= self.scList,
                    groundStations= self.gsList,

                    customHarmonicsBool= envProperties[ 'custom_flag' ],
                    customHarmonicsFile= customHarmonicsFile,

                    skipArcCheck= True
                )
            #case 'Mars': ...
            case _: raise ValueError(
                f"Environment central body not recognized: {self.centralBody}"
            )

        
        env.make_propagation_settings(
            dependentVariables= env.make_dependent_variables(
                centralBodyName= env.frameOriginBody
            ),
            keepEnvironment= keepEnv,
        )

        return env

    def save_environment_harmonics( 
        self, 
        env: environmentClass, 
        runDir: str,
        nameCsv: str,
        nameMap: str ):
        # Save harmonics as csv ...
        harmonics = harmonicsClass.from_environment( env )
        harmonics.save_coefficients( runDir, nameCsv )
        # and map. 
        pyshHarms = pyshtoolsClass.from_harmonicsClass( harmonics )
        pyshHarms.plot_gravity_anomaly(
            title= 'Gravity Anomaly Map', show= False, save= True,
            fileDir= runDir, fileName= nameMap
        )

    def simulate_reality( self, save: bool= True ):
        print( 'Simulating reality.')
        # Make reality environment and settings. 
        self.envReal = self.make_environment( 
            envType= 'global', envProperties= self.envRealProperties )

        # Simulate reality.
        self.envReal.propagate_global()
        # Save propagation and harmonics. 
        if save: 
            self.envReal.save_per_arc_propagation( runDir= self.runDir )
            
            self.save_environment_harmonics( env= self.envReal, runDir= self.runDir,
                nameCsv= 'real_harmonics.csv', nameMap= 'real_harmonics_map.png' 
                )

        log_memory( self.runLog, stage= "reality simulated" )

        # Saves input.
        self.inputData.save_input( filePath= self.runDir )

    def make_observations( 
        self, 
        env: environmentClass 
        ) -> tuple[ observationsClass, list[ observationsClass ] ]:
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
        obsList = []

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
                            environment= env,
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
            obsList.append( obsObject )

        # Merged observations object.
        obsMerged = merge_observations(
            observationList= obsList
        )

        return obsMerged, obsList

    def simulate_observations( self, save: bool= True ):
        print( 'Simulating observations.')
        reset_peak_memory()

        # Make merged observations and list. 
        obsMerged, obsList = self.make_observations( env= self.envReal )
        
        # Simulates observations and saves observation collection. 
        obsMerged.simulate_observation()

        # NOTE:: Applies to estimator, not used in observations. 
        # Applies weighing factor to observations. 
        for observation in obsList:
            if observation.weightSigma > 0.0:
                # Sets weight from attribute.
                obsMerged.obsCollection.set_constant_weight(
                    weight= 1 / ( observation.weightSigma ** 2 ),
                    observation_parser= observation_parser(
                        link_ends= observation.linkEndIds
                    )
                )

        log_memory( self.runLog, stage= "observations simulated" )

        if save: 
            assert isinstance( obsMerged, observationsClass )
            obsMerged.save_per_arc_observations( 
                runDir= self.runDir, lightTimeMargin= self.obsMargin 
            )

    def make_acceleration_noise( self ):

        # Global start and end epochs. 
        startEpoch  = self.estimationProperties[ 'start_epoch' ]
        endEpoch    = self.estimationProperties[ 'start_epoch' ] + \
                         date_to_seconds( 
                            date= self.estimationProperties[ 'total_len' ] )
        step        = self.envRealProperties[ 'step' ]

        seed        = self.estimationProperties[ 'noise_seed' ]
        sigma       = self.estimationProperties[ 'accel_sigma' ]

        # Makes noise for acceleration measurements. 
        self.noiseRng = noiseRng( seed= seed )
        self.noiseRng.make_normal(
            startEpoch= startEpoch,
            endEpoch= endEpoch,
            timeStep= step,
            sigma= sigma
        )

    def make_arc_parameters( 
        self, 
        env: environmentClass
        ) -> tuple[ EstimatableParameterSet, list[ EstimatableParameterSettings ] ]:

        # Initial state parameter (mandatory)
        arcParameters = initial_states(
            propagator_settings= env.arcPropagationSettings,
            bodies= env.systemOfBodies
        )

        arcParameterSet = create_parameter_set(
            parameter_settings= arcParameters,
            bodies= env.systemOfBodies
        )

        return arcParameterSet, arcParameters

    def make_global_parameters( 
        self, 
        env: environmentClass 
        ) -> tuple[ EstimatableParameterSet, list[ EstimatableParameterSettings ] ]:

        _ , arcGlobalParameters = self.make_arc_parameters( env )

        arcGlobalParameters.append(
            spherical_harmonics_c_coefficients(
                body= env.frameOriginBody,
                maximum_degree= self.estimationProperties['est_degree'],
                maximum_order= self.estimationProperties['est_degree'],
                minimum_degree= 2,
                minimum_order= 0 
            )
        )
        arcGlobalParameters.append(
            spherical_harmonics_s_coefficients(
                body= env.frameOriginBody,
                maximum_degree= self.estimationProperties['est_degree'],
                maximum_order= self.estimationProperties['est_degree'],
                minimum_degree= 2,
                minimum_order= 1 
            )
        )

        arcGlobalParamSet = create_parameter_set(
            parameter_settings= arcGlobalParameters,
            bodies= env.systemOfBodies
        )

        return arcGlobalParamSet, arcGlobalParameters

    # TODO: Will need to be altered if apriori info is considered.
    def make_global_equation( 
        self,
        globalParamNum: int,
        startArc: int,
        endArc: int,
        ) -> tuple[ NDArray, NDArray ]:

        # Zero global equation elements. Depend on number of global parameters. 
        nG = np.zeros( ( globalParamNum, globalParamNum ) )
        rightG = np.zeros( globalParamNum )

        # Collect and add up all arc reduced normal equations. 
        for arcIndx in range( startArc, endArc + 1 ):
            # Single arc folder. 
            arcDir = make_folder( 
                path= self.runDir, prefix= ARCPREFIX, number= arcIndx
            )

            # Reads saved values. 
            arcNormalEqs = np.load( arcDir + ARCNORMALEQS )
            nG += arcNormalEqs[ 'nRed' ]
            rightG += arcNormalEqs[ 'rightRed' ]

        # Add apriori information here. After the summation is done and only
        # using the global parameter covariance. 

        return nG, rightG

    def run_per_arc_estimates(
        self,
        endArc: int | None= None,
        startArc: int= 0,
        maxWorkers: int | None= None,
        ) -> int:
        """
        Runs the arcwise parameter estimation for a range of arcs in parallel,
        one process per arc. Logs the peak memory of each arc and an upper
        bound of the total memory during the arc phase to the run log.
        Args:
            endArc (int | None): last arc to estimate (inclusive). If None, the
                highest arc folder in the run directory is used. Defaults to None.
            startArc (int): first arc to estimate. Defaults to 0.
            cpuMargin (int): number of CPUs kept free when maxWorkers is not
                given. Defaults to 4.
            maxWorkers (int | None): maximum number of arcs estimated at the
                same time. If None, uses the number of CPUs minus cpuMargin,
                capped by the number of arcs. Defaults to None.
        Returns:
            int: endArc - startArc.
        Raises:
            RuntimeError: if one or more arc estimates failed (including
                processes killed, e.g. by running out of memory).
        """
        if endArc is None:
            endArc = get_highest_folder( path= self.runDir, prefix= ARCPREFIX )
            
        check_arc_sweep( 
            runDir= self.runDir, startArc= startArc, endArc= endArc )

        arcs = range( startArc, endArc + 1 )
        print('Starting arcwise parameter estimation.')
        ### Multiprocessing stuff. NOTE: Mostly AI.
        # Multiprocessing workers.
        cpuCount = os.cpu_count()
        assert cpuCount is not None
        
        maxWorkers = get_max_workers(
                    globalParams= self.get_global_param_num(),
                    arcLen= (self.envReal.arcLength),
                    safety= 0.0
                )
                
        if maxWorkers: maxWorkers = min( maxWorkers, len( arcs ) )

        # Limits number of threads per numpy linear algebra operations. 
        for var in ( 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS' ):
            os.environ[ var ] = '1'

        ctx = mp.get_context( 'spawn' )
        failed = {}
        arcPeaks = {}

        with futures.ProcessPoolExecutor(
            max_workers= maxWorkers, mp_context= ctx,
            max_tasks_per_child= 1 ) as executor:

            # Start all arcs. At most maxWorkers run at the same time; the rest wait.
            futureToArc = {
                executor.submit( exe_arcwise_estimate, self.inputData,
                                 self.runDir, arc, self.iteration ): arc
                for arc in arcs
            }
            # Report each arc as it finishes, in whatever order that happens.
            for future in futures.as_completed( futureToArc ):
                arc = futureToArc[ future ]
                try:
                    _, peakGB = future.result()
                    arcPeaks[ arc ] = peakGB
                    print( f'Arc {arc} estimated. Peak mem: {peakGB:.2f} GB' )
                except futures.process.BrokenProcessPool:
                    failed[ arc ] = 'process killed (likely out of memory)'
                except Exception as error:
                    failed[ arc ] = f'{type( error ).__name__}: {error}'
        # ---- All arcs have finished here. ----

        for arc in sorted( arcPeaks ):
            log_arc_peak( 
                self.runLog, 
                arc, 
                arcPeaks[ arc ], 
                self.iteration,
                opType= 'estimate' )
        if arcPeaks:
            # Upper bound of total memory during the arc phase: the largest
            # peaks of maxWorkers arcs running at the same time.
            worstCase = sum( sorted( arcPeaks.values() )[ -maxWorkers: ] )
            with open( self.runLog, 'a' ) as file:
                file.write( f'{"":<10}{self.iteration:>5}  '
                            f'{
                    f"arcwise estimate, {maxWorkers} workers (bound)":<32}\
                    {"":>8}{worstCase:9.2f}\n' )

        if failed:
            raise RuntimeError(
                f'Iteration {self.iteration}: arc estimates failed: {failed}'
            )

        return endArc - startArc + 1

    def run_per_arc_normal_eqs(
        self,
        endArc: int | None= None,
        startArc: int= 0,
        maxWorkers: int | None= None,
        ) -> int:
        """
        Runs the arcwise parameter estimation for a range of arcs in parallel,
        one process per arc. Logs the peak memory of each arc and an upper
        bound of the total memory during the arc phase to the run log.
        Args:
            endArc (int | None): last arc to estimate (inclusive). If None, the
                highest arc folder in the run directory is used. Defaults to None.
            startArc (int): first arc to estimate. Defaults to 0.
            cpuMargin (int): number of CPUs kept free when maxWorkers is not
                given. Defaults to 4.
            maxWorkers (int | None): maximum number of arcs estimated at the
                same time. If None, uses the number of CPUs minus cpuMargin,
                capped by the number of arcs. Defaults to None.
        Returns:
            int: endArc - startArc.
        Raises:
            RuntimeError: if one or more arc estimates failed (including
                processes killed, e.g. by running out of memory).
        """
        if endArc is None:
            endArc = get_highest_folder( path= self.runDir, prefix= ARCPREFIX )
            
        check_arc_sweep( 
            runDir= self.runDir, startArc= startArc, endArc= endArc )

        arcs = range( startArc, endArc + 1 )
        print('Starting arcwise reducing normal equations.')
        ### Multiprocessing stuff. NOTE: Mostly AI.
        # Multiprocessing workers.
        cpuCount = os.cpu_count()
        assert cpuCount is not None
        
        # TODO: Margin should be made into something that depends on expected memory usage.  
        maxWorkers = get_max_workers(
            globalParams= self.get_global_param_num(),
            arcLen= (self.envReal.arcLength),
            safety= 0.0
        )
        
        if maxWorkers: maxWorkers = min( maxWorkers, len( arcs ) )

        # Limits number of threads per numpy linear algebra operations. 
        for var in ( 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS' ):
            os.environ[ var ] = '1'

        ctx = mp.get_context( 'spawn' )
        failed = {}
        arcPeaks = {}

        with futures.ProcessPoolExecutor(
            max_workers= maxWorkers, mp_context= ctx,
            max_tasks_per_child= 1 ) as executor:

            # Start all arcs. At most maxWorkers run at the same time; the rest wait.
            futureToArc = {
                executor.submit( exe_arcwise_normal_eqs, self.inputData,
                                    self.runDir, arc, self.iteration ): arc
                for arc in arcs
            }
            # Report each arc as it finishes, in whatever order that happens.
            for future in futures.as_completed( futureToArc ):
                arc = futureToArc[ future ]
                try:
                    _, peakGB = future.result()
                    arcPeaks[ arc ] = peakGB
                    print( f'Arc {arc} equations obtained. Peak mem: {peakGB:.2f} GB' )
                except futures.process.BrokenProcessPool:
                    failed[ arc ] = 'process killed (likely out of memory)'
                except Exception as error:
                    failed[ arc ] = f'{type( error ).__name__}: {error}'
        # ---- All arcs have finished here. ----

        for arc in sorted( arcPeaks ):
            log_arc_peak( 
                self.runLog, 
                arc, 
                arcPeaks[ arc ], 
                self.iteration,
                opType= 'norm. eqs.'
            )
        if arcPeaks:
            # Upper bound of total memory during the arc phase: the largest
            # peaks of maxWorkers arcs running at the same time.
            worstCase = sum( sorted( arcPeaks.values() )[ -maxWorkers: ] )
            with open( self.runLog, 'a' ) as file:
                file.write( f'{"":<10}{self.iteration:>5}  '
                            f'{
                    f"arcwise normal eqs, {maxWorkers} workers (bound)":<32}\
                    {"":>8}{worstCase:9.2f}\n' )

        if failed:
            raise RuntimeError(
                f'Iteration {self.iteration}: arc normal eqs failed: {failed}'
            )

        return endArc - startArc + 1

    def load_estimated_harmonics( 
        self, 
        iteration: int= 1,
        startingIteration: bool= False, 
        ) -> harmonicsClass | None :
        ''' Loads the estimated gravity field harmonics for a given iteration.

        If startingIteration is True, the reference harmonics are loaded
        from the reference environment's 'custom_file'. They are also saved
        to the iteration history folder (ITERATIONHISTORY) as the iteration 0
        estimate (ESTHARMONICS + '000.csv'), so later iterations have a
        starting point. The folder is created if needed. In this case
        'iteration' is ignored.

        Otherwise, the harmonics are read from the iteration history file
        for the given iteration (e.g. iteration= 3 ->
        ESTHARMONICS + '003.csv').

        Args:
            iteration (int): Iteration number of the estimate to load. Only
                used if startingIteration is False. Defaults to 1.
            startingIteration (bool): If True, loads the reference harmonics
                and saves them as the iteration 0 estimate. Defaults to False.

        Returns:
            harmonicsClass: The estimated harmonics for that iteration.
        '''

        # Load reference harmonics if reference does not exist.
        if startingIteration and self.zeroEst:
            estHarms = harmonicsClass.from_file( 
                self.envRefProperties[ 'custom_file' ] )
            
            # Truncate to desired degree.
            estHarms.truncate( self.estimationProperties[ 'est_degree' ])

            # Make folder if it doesn't exist. 
            Path( self.runDir + ITERATIONHISTORY ).mkdir( 
                parents= True, exist_ok= True )

            estHarms.save_coefficients(
                fileDir= self.runDir + ITERATIONHISTORY + est_harms_filename( 0 )
            )
        else: 
            return harmonicsClass.from_file( 
                self.runDir + ITERATIONHISTORY + est_harms_filename( 
                    iteration= iteration ) ) 

    ### CORRECTION METHODS.
    def apply_static_harmonics_correction( 
        self,
        deltaGlobalParams: NDArray,
        **kwargs ) -> None:

        # Total number of harmonic terrms
        totalHarmsTerms =  sum(
            get_coefficient_index( self.estimationProperties[ 'est_degree' ] )
        )
        deltaHarmsArr = deltaGlobalParams[ :totalHarmsTerms ] 
        # Load previously estimated harmonics. 
        # TODO: This currently applies it to the iteration-1 estimate even if
        # the best one is not that. Correct
        estHarms = self.load_estimated_harmonics( 
            self.iteration - 1 )
        assert isinstance( estHarms, harmonicsClass )

        estHarmsArr = estHarms.get_coeffs_flat()
        # Add correction. 
        estHarmsNewArr = estHarmsArr + deltaHarmsArr 

        # Create new estimated harmonics. 
        estHarmsNew = harmonicsClass.from_flat_arr(
            flatArr= estHarmsNewArr,
            degree= estHarms.maxDegree,
            gravityParameter= estHarms.gravityParameter,
            referenceRadius= estHarms.referenceRadius  
        )

        # Save.
        estHarmsNew.save_coefficients(
            fileDir= self.runDir + ITERATIONHISTORY,
            fileName= est_harms_filename( self.iteration )
        )

    def apply_global_correction( 
        self, 
        deltaGlobalParams: NDArray,
        **kwargs
        ) -> None: 

        # NOTE: If additional parameters are added make sure to add them here.
        self.apply_static_harmonics_correction(
            deltaGlobalParams= deltaGlobalParams,
            **kwargs
        )
    # TODO: Change as more global parameters added
    def get_global_param_num( self ):

        params = []

        # Harmonic coefficients
        params.append( sum( get_coefficient_index( 
            self.estimationProperties['est_degree'] ) ) )

        # Sum
        return int( sum( params ) )

    def get_global_correction( 
        self,
        startArc: int= 0,
        endArc: int | None= None,
        ): 
        print( 'Calculating global correction vector.' )

        if not endArc: 
            endArc = get_highest_folder( 
                path= self.runDir, prefix= ARCPREFIX )
        check_arc_sweep( 
            runDir= self.runDir, startArc= startArc, endArc= endArc )


        # Number of global parameters. 
        # TODO: Should make a global param number method that doesn't depend
        # on creating parameters again. 
        globalParamNum = self.get_global_param_num()

        # Assemble global equations. 
        nG, rightG = self.make_global_equation(
            globalParamNum= globalParamNum, startArc= startArc, endArc= endArc
        )

        # Solve for global parameter correction and covariance. 
        deltaG = np.linalg.solve( nG, rightG )
        covarG = np.linalg.inv( nG )        # Cholesky not applied here. 

        return deltaG, covarG, int( globalParamNum )

    def apply_arcwise_correction( 
        self, 
        deltaG: NDArray,
        startArc: int= 0,
        endArc: int | None= None
        ):

        if not endArc: 
            endArc = get_highest_folder( 
                path= self.runDir, prefix= ARCPREFIX )
        check_arc_sweep( 
            runDir= self.runDir, startArc= startArc, endArc= endArc )

        for arc in range( startArc, endArc + 1):
            arcDir = make_folder( 
                path= self.runDir, prefix= ARCPREFIX, number= arc 
            )
            # Load arc split normal equations.
            arcEqs = np.load( file= arcDir + ARCNORMALEQS )
            # Specific elements. 
            nLL = arcEqs[ 'nLL' ]
            rightL = arcEqs[ 'rightL' ]
            nLG = arcEqs[ 'nLG' ]

            # Auxiliary block
            aBlock = rightL - nLG @ deltaG
            # Cholesky for inverse.
            nLLDec = cho_factor( nLL )
            # Solve for arc correction.
            deltaArc = cho_solve( nLLDec, aBlock )

            paramsArc = load_last_arcwise_estimate( 
                arcDir= arcDir, fileName=  ARCPARAMSFILE )
            newParams = paramsArc + deltaArc

            log_arcwise_parameters( 
                filePath= arcDir + ARCPARAMSFILE,
                iteration= self.iteration,
                arcParameters= newParams 
                )


    ### CONVERGENCE METHODS 
    def get_arcwise_residuals( 
        self,
        startArc: int= 0,
        endArc: int | None= None
    ):
        if not endArc: 
            endArc = get_highest_folder( 
                path= self.runDir, prefix= ARCPREFIX )
        check_arc_sweep( 
            runDir= self.runDir, startArc= startArc, endArc= endArc )

        # Zero initial vals. 
        currentRes = 0
        resNum = 0
        cost = 0
        
        # Sweep arcs.
        for arc in range( startArc, endArc + 1):
            arcDir = make_folder( self.runDir, ARCPREFIX, arc )

            # Load previous iteration residuals. 
            lastResidData = load_last_arcwise_estimate( 
                arcDir= arcDir, fileName= ARCRESIDUALS )

            # Adds sum of squared residuals divided by residuals num.
            currentRes += lastResidData[1] / lastResidData[0]
            # Adds residual num.
            resNum += lastResidData[0]
            # Adds cost of each arc. 
            cost += lastResidData[2]

        # Squares for residual rms.
        resRms = np.sqrt( currentRes )

        # Returns residuals rms and cost function. 
        return resRms, resNum, cost 

    def get_best_iteration( 
        self,
        path: str | None= None 
        ) -> tuple[ int, NDArray ]: 

        if not path: fName = self.runDir + GLOBALRESIDUALS
        else: fName = path

        # Read global residuals/cost file.
        globalResults = np.loadtxt(
            fname= fName,
            delimiter= ','
        )

        if np.ndim( globalResults ) == 1:
            bestResults = globalResults # Case for single-iteration runs. 
            bestIter = 1
        else: 
            minCost = min( globalResults [:,3] ) # Get minimum cost. 
            minCostIdx = np.where( globalResults[:,3] == minCost )

            bestResults = globalResults[ minCostIdx, : ][0,0]
            bestIter = int( globalResults[ minCostIdx, 0 ][0,0] )
        

        return bestIter, bestResults


    ### SAVE METHODS.
    def save_global_covariance( 
        self, 
        iteration: int,
        covMatx: NDArray,
        saveSeparate: bool= True
        ):
        # Filepath
        filePath = self.runDir + ITERATIONHISTORY + GLOBALCOV + f'{iteration:03d}'
        # Empty data dict. 
        data = dict()

        # Number of harmonic parameters.
        # NOTE: Needs to be altered if more global parameters are added. 
        harmParamNum = sum( get_coefficient_index(
            self.estimationProperties[ 'est_degree' ]
        ) )

        # Extract harmonic parameter covariance section. 
        # NOTE: Needs to be altered if more global parameters are added. 
        data[ KEYHARMCOV ] = covMatx[ :harmParamNum, :harmParamNum ]

        if saveSeparate:
            np.savez( file= filePath, **data )
        else: np.savez( file= filePath, covMatx= covMatx )

    def save_best_iteration(
        self,
        bestIter: int,
        bestResults: NDArray,
        saveCov: bool= True,
        saveSeparate: bool= True
    ) -> None:

        # Copies harmonics of best iteration.
        shutil.copy2(
            src= self.runDir + ITERATIONHISTORY + ESTHARMONICS + f'{bestIter:03d}.csv',
            dst= self.runDir + BESTHARMS
        )

        # Copies covariance from best iteration. 
        covBest = np.load(
            self.runDir + ITERATIONHISTORY + GLOBALCOV + f'{bestIter:03d}.npz'
        )

        bestIterDict = dict()

        if saveCov:
            if saveSeparate:    # Adds all separated covariance blocks. 
                bestIterDict = { key:covBest[ key ] for key in covBest.files }
            else:   # Or not
                bestIterDict[ KEYBESTCOV ] = covBest 

        # Adds results of best iteration.
        bestIterDict[ KEYBESTITER ] = bestIter
        bestIterDict[ KEYBESTRESULTS ] = bestResults

        # Saves to npz. 
        np.savez(
            file= self.runDir + BESTITER,
            **bestIterDict
        )

    def save_best_arcwise_parameters(
        self,
        bestIter: int,
        startArc: int= 0,
        endArc: int | None= None,
        fmt: str = "%26.17e" 
    ):

        if not endArc: 
            endArc = get_highest_folder( 
                path= self.runDir, prefix= ARCPREFIX )
        check_arc_sweep( 
            runDir= self.runDir, startArc= startArc, endArc= endArc )
        
        # Sweep arcs.
        for arc in range( startArc, endArc + 1):
            # Arc directory. 
            arcParamsFile = make_folder( 
                self.runDir, ARCPREFIX, arc ) + ARCPARAMSFILE

            # Load data. 
            arcParams = np.loadtxt( 
                arcParamsFile, delimiter= ",", comments= "#", ndmin= 2 )
            # Row of best iteration.
            bestIterRow = np.squeeze( arcParams[ 
                np.where( arcParams[:,0] == bestIter ), 1: ] )
            if np.ndim( bestIterRow ) > 1:
                bestIterRow = bestIterRow[ -1 ]

            # Save at end of file.
            with open( arcParamsFile, "a" ) as file:
                file.write( "# Best iteration parameters: \n" )
                row = np.concatenate( ( [ bestIter ], bestIterRow ) )
                np.savetxt( 
                    file, [ row ], fmt= [ "%5d" ] + [ fmt ] * bestIterRow.size, 
                    delimiter= "," )

    def save_memory_summary(
        self,
        runLog: str,
        globalParamNum: int,
        sumLog: str= SUMMARYLOG,
    ):
        # Summary path.
        summPath = self.runDir + sumLog

        # Time step of reference.
        stepRef = self.envRefProperties[ 'step' ]
        # Time step of reality.
        stepReal = self.envRealProperties[ 'step' ]

        # Column names and widths, shared by the header and the values.
        names  = [ 'estStep', 'realStep', 'nGlobal', 'maxNumObs' ]
        widths = [ 9, 10, 9, 10 ]

        memSummary, obsNumPerArc = get_memory_summary( logPath= runLog )

        with open( summPath, "w" ) as file:

            file.write( f"# Estimate parameters.\n" )
            file.write( "#" + names[ 0 ].rjust( widths[ 0 ] - 1 )
                + "".join( name.rjust( width ) for name, width in zip(
                     names[ 1: ], widths[ 1: ] ) )
                + "\n" )
            file.write( 
                f"{stepRef:9.1f}{stepReal:10.1f}{globalParamNum:9d}{
                    np.max( obsNumPerArc ):10d}\n" )

        # Summarize memory log. 
        
        save_memory_summary( summary= memSummary,
            summaryPath= summPath, logPath= runLog )
        
    def initial_harmonic_estimate( self ):

        if self.zeroEst:
            # Save reference harmonics as 0th estimate. 
            self.load_estimated_harmonics( startingIteration= True )
            
            # Iteration num 1. 
            self.iteration = 1
        else:
            # Load best iteration and set as current iteration. 
            self.iteration = np.load( 
                self.runDir + BESTITER )[ KEYBESTITER ] + 1

        reset_peak_memory()

    ### Main method. 
    def run_multiarc_estimation( 
        self,
        maxIters: int= 3,
        maxItersNoChange: int= 3,
        minResidual: float= 0.0,
        saveSeparate: bool= True,
        maxWorkers: int | None = None,
        ): 

        # Simulate reality and observations if zeroth estimate. 
        if self.zeroEst:
            self.simulate_reality()
            self.simulate_observations()
        
        # Initialized residual and iterations. 
        oldRes = 1e12
        itersNoChange= 0
        # Current iterations. 
        # Differs from overall iterations if previous estimate is being used. 
        itersCurrent = 1

        # Assumes existing reality and observation simulations. 
        stopFlag = False

        # Initializes harmonic estimate. 
        self.initial_harmonic_estimate()

        while itersCurrent <= maxIters and not stopFlag:

            print(f'========== ITERATION {itersCurrent} OF {maxIters} ==========')
            # Per arc estimates. 
            self.run_per_arc_estimates( maxWorkers= maxWorkers )
            reset_peak_memory()
            self.run_per_arc_normal_eqs( maxWorkers= maxWorkers )

            print( '==> Arcwise estimate complete.' )
            # Note current residuals.
            resCurrent, resNum, costCurrent = self.get_arcwise_residuals()

            # Check for convergence and log global residual and cost. 
            stopFlag, itersNoChange = check_convergence(
                maxItersNoChange= maxItersNoChange,
                itersNoChange= itersNoChange,
                minResidual= minResidual,
                currentResidual= resCurrent,
                oldResidual= oldRes
             )
            log_residuals_and_cost(
                filePath= self.runDir + GLOBALRESIDUALS,
                iteration= self.iteration,
                resSumSqrd= resCurrent,
                cost= costCurrent,
                resNum= resNum,
                columnNames= [ "iter", "nRes", "ResRMS", "cost" ]
            )

            # Apply global correction. 
            deltaG, covarG, globalParamNum = self.get_global_correction()
            log_memory( self.runLog, 'global corrections obtained', self.iteration )

            # Save global covariance.
            self.save_global_covariance(
                iteration= self.iteration,
                covMatx= covarG,
                saveSeparate= saveSeparate
            )
            
            # Apply corrections.
            print( '==> Applying corrections.' )
            reset_peak_memory()
            self.apply_global_correction( deltaGlobalParams= deltaG )
            log_memory( self.runLog, 'global correction applied', self.iteration )

            reset_peak_memory()
            self.apply_arcwise_correction( deltaG= deltaG )
            log_memory( self.runLog, 'arc-wise corrections applied', self.iteration )
            
            print( f'Current residuals= {resCurrent} ')
            print( f'Current cost function= {costCurrent} ')
            oldRes = resCurrent 

            self.iteration += 1
            itersCurrent += 1

        bestIteration, bestResults = self.get_best_iteration()
        print( f'Best iteration: {bestIteration} with residual rms: {bestResults[2]}')
        self.save_best_iteration( 
            bestIter= bestIteration, 
            bestResults= bestResults,
            saveCov= True,
            saveSeparate= saveSeparate )
        self.save_best_arcwise_parameters(
            bestIter= bestIteration
        )
        self.save_memory_summary( 
            runLog= self.runDir + MEMORYLOG,
            globalParamNum= globalParamNum )
        

# =============================================================================

class singleArcEstimator ( multiArcEstimator ): # =============================

    def __init__(
        self, 
        inputData: yamlInput, 
        arcDir: str,
        runDir: str,
        ) -> None:

        self.inputData = inputData
        self.arcDir = arcDir
        self.runDir = runDir
        self.noiseRng = None

        self.parse_input()

        spice.load_standard_kernels()


    ### CHECKED 
    def get_arc_real_inital_state( self ):
        ''' Loads the real propagation results of an arc and returns the
        initial state at the first epoch of that arc.

        The initial state is a flattened array with the initial states of all
        propagated spacecraft, stacked in propagation order. Each spacecraft
        contributes 6 values (position and velocity). For example, with 2
        spacecraft the array has 12 values: the first 6 belong to the first
        spacecraft and the last 6 to the second.

        Args:
            arcDir (str): Path to the arc directory containing the real
                propagation results (REALARC).

        Returns:
            np.ndarray: Flattened initial state of all spacecraft, with shape
                (6 * number of spacecraft,).
        '''
        # Arc states.
        arcStates = SingleArcSimulationResults.load_from_binary( # type: ignore
            self.arcDir + REALARC ) 
        
        # Return initial state.
        return result2array( arcStates.state_history )[0,1:]
    
    def get_arc_offset_initial_state( self, stateOffset: NDArray ):
        # Get real initial state. 
        initialState = self.get_arc_real_inital_state( )
        # Number of spacecraft. 
        spacecraftNum = len( self.scPropertiesList )
        # Return offset. 
        return initialState + np.tile( stateOffset, spacecraftNum )

    ### CHECKED 
    def make_arc_environment( 
        self, 
        initialState: NDArray,
        iteration: int
        ): 

        # Make acceleration noise. 
        self.make_acceleration_noise()

        # Make arc-wise reference environment. 
        self.envRef = self.make_environment( 
            envProperties= self.envRefProperties,
            envType= 'arc',
            arcDir= self.arcDir,
            iteration= iteration
        )

        # If noise accelration sigma is > 0 applies acceleration noise. 
        if self.estimationProperties[ 'accel_sigma' ] > 0:
            accNoise = True
            self.make_acceleration_noise()
        else: accNoise = False

        # Make reference environment propagation settings. 
        # NOTE: This is already done in make_environment. 
        # CArefull!!! It overwrites anything done in that step. 
        self.envRef.make_propagation_settings(
            dependentVariables= self.envRef.make_dependent_variables(
                centralBodyName= self.envRef.frameOriginBody,
                extraVariables= None
            ),
            importInitialStates= True,
            initialStatesArray= initialState,

            accNoise= accNoise,
            rng= self.noiseRng
        )

    def simulate_arc_propagation( 
        self,
        iteration: int,
        save: bool= True
        ):
        '''Verification method. Propagates arc reference environment.'''

        # Path for initial state best estimate.
        arcParametersPath = self.arcDir + ARCPARAMSFILE

        # Imports initial state if a better estimate does not exist. 
        if Path( arcParametersPath ).is_file():
            arcState = load_last_arcwise_estimate( 
                arcDir= self.arcDir, fileName= ARCPARAMSFILE )
        else:
            arcState = self.get_arc_offset_initial_state(
                stateOffset= self.estimationProperties['state_offset']
            )
            # TODO: Generalize for initial parameters. 
            log_arcwise_parameters( 
                filePath= self.arcDir + ARCPARAMSFILE, iteration= 0,
                arcParameters= arcState 
            )

        
        # Reference environment. 
        self.make_arc_environment( 
            initialState= arcState,
            iteration= iteration,
        )

        self.envRef.propagate_global()

        if save: self.envRef.save_global_propagation(
            saveDir= self.arcDir,
            filename= REFARC
        )
    
    ### CHECKED (At least working as it should)
    def get_arc_observations( self ):

        return  ObservationCollection.load_from_binary( # type: ignore
                    self.arcDir + OBSARC )

    def set_arc_observation_weight( 
        self, 
        arcObsCollection: ObservationCollection,
        obsList: list[ observationsClass ] ) -> None:

        for obs in obsList:
            # Sets weight if it is defined. 
            if obs.weightSigma > 0.0:
                arcObsCollection.set_constant_weight(
                    weight= 1 / ( obs.weightSigma ** 2 ),
                    observation_parser= observation_parser(
                        link_ends= obs.linkEndIds
                    )
                )

    def make_arc_estimator( 
        self,
        parameterSet: EstimatableParameterSet,
        stateEstimate: bool= True
        ): 

        # Make merged observations.
        obsMerged, obsList = self.make_observations( env= self.envRef )

        # Extract model settings for estimator. 
        assert isinstance( obsMerged, observationsClass )
        obsModelSettings = obsMerged.observationModelSettings

        # Get arc observations. 
        arcObsCollection = self.get_arc_observations() 
        self.set_arc_observation_weight( arcObsCollection, obsList )

        # Make estimator. 
        estimator = Estimator(
            bodies= self.envRef.systemOfBodies,
            estimated_parameters= parameterSet,
            observation_settings= obsModelSettings,
            propagator_settings= self.envRef.arcPropagationSettings
        )

        # If only arc parameters, applies final correction (Static harmonics)
        # and iterates n-times. Otherwise one iteration and no applying.
        if stateEstimate: 
            applyCorrection = True
            iterations= self.maxIterations
        else: 
            applyCorrection= False
            iterations= 1


        # Make estimator input.
        estimatorInput = EstimationInput(
            observations_and_times= arcObsCollection,
            convergence_checker= estimation_convergence_checker(
                maximum_iterations= iterations,
                minimum_residual_change= self.minResidualChange
            ),
            inverse_apriori_covariance= [],
            apply_final_parameter_correction= applyCorrection,
        )

        #estimatorInput.use_sparse_design_matrix= True

        # Define estimator settings.
        estimatorInput.define_estimation_settings(
            print_output_to_terminal= False,                # These two can be made into inputs. 
            condition_number_warning_each_iteration= False, # These two can be made into inputs. 
            limit_condition_number_for_warning= float( 'nan' ),
            save_design_matrix= True,
        )

        return estimator, estimatorInput
        
    def estimate_arc_state( self ):

        arcParameterSet, _ = self.make_arc_parameters( self.envRef )

        # Make estimator and input.
        estimator, estimationInput = self.make_arc_estimator(
            parameterSet= arcParameterSet
        )

        # Run estimation. 
        estimationOutput = estimator.perform_estimation(
            estimation_input= estimationInput
        )

        return estimationOutput, estimationInput

    def run_arc_estimate( 
        self,
        iteration: int,
        save: bool= True,
        ):
        ''' Runs the local (arc-wise) estimation for this arc and builds the
        arc's split and reduced normal equations for the global solve.

        Steps:
            1. Takes the arc initial state from the last logged estimate
               (ARCPARAMSFILE). If that file does not exist, uses the real
               initial state plus the 'state_offset' from the estimation
               properties.
            2. Builds the reference environment for this arc and iteration,
               then estimates the arc's initial states.
            3. Logs the converged initial states to ARCPARAMSFILE.
            4. Builds the normal equations (local + global parameters) around
               the converged initial states.
            5. Splits and reduces the normal equations.

        As a consequence of calling this function, the following files are
        written to the arc directory (self.arcDir):
            - ARCPARAMSFILE: a row with the converged arc parameters is
              appended for this iteration.
            - ARCNORMALEQS: the split normal equations (nLL, nLG, rightL)
              and the reduced normal equations (nRed, rightRed) for this arc.
              This file is overwritten on every call.
            - ESTIMATEARCOUT: the local estimation output (only if save is
              True).

        Args:
            iteration (int): Current global iteration. The reference
                environment uses the harmonics estimated in the previous
                iteration (iteration - 1). Also used as the row label in
                ARCPARAMSFILE.
            save (bool): If True, saves the local estimation output to
                ESTIMATEARCOUT. Defaults to True. Does not affect the saving
                of ARCPARAMSFILE or ARCNORMALEQS.
        '''

        memoryLog = self.arcDir + MEMORYLOG
        log_memory( memoryLog, 'start estimate', iteration )

        # Path for initial state best estimate.
        arcParametersPath = self.arcDir + ARCPARAMSFILE

        # Imports initial state if a better estimate does not exist. 
        if Path( arcParametersPath ).is_file():
            arcState = load_last_arcwise_estimate( 
                arcDir= self.arcDir, fileName= ARCPARAMSFILE )
        else:
            arcState = self.get_arc_offset_initial_state(
                stateOffset= self.estimationProperties['state_offset']
            )
            # TODO: Generalize for initial parameters. 
            log_arcwise_parameters( 
                filePath= self.arcDir + ARCPARAMSFILE, iteration= 0,
                arcParameters= arcState 
            )

        
        # Reference environment. 
        self.make_arc_environment( 
            initialState= arcState,
            iteration= iteration,
        )
        log_memory( memoryLog, 'reference environment made', iteration )

        # Run estimation.
        estimationOutput, estimationInput = self.estimate_arc_state()
        log_memory( memoryLog, 'arc state estimated', iteration )

        # Number of arc parameters. 
        arcParameterNum = int( np.size( estimationOutput.final_parameters ) )

        if save: 
            log_residuals_and_cost(
                filePath= self.arcDir + ARCRESIDUALS,
                iteration= iteration,
                estimateOutput= estimationOutput,
                estimateInput= estimationInput
            )
            
    def run_arc_normal_eqs( 
        self,
        iteration: int,
        save: bool= True,
        ):
        memoryLog = self.arcDir + MEMORYLOG
        log_memory( memoryLog, 'start normal Eqs.', iteration )

        # Load last arcwise arc-parameter estimate. 
        lastArcParams = load_last_arcwise_estimate(
                arcDir= self.arcDir,
                fileName= ARCPARAMSFILE
            ).squeeze()

        stateParamNum = get_state_param_num( 
            spacecrafts= self.scPropertiesList )

        self.make_arc_environment(
            initialState= lastArcParams[ :stateParamNum ],
            iteration= iteration
        )

        nMatx, rightSide = self.get_arc_normal_eqs( 
            arcState= lastArcParams[ :stateParamNum ],
            iteration= iteration )
        log_memory( memoryLog, 'normal equations built', iteration )

        self.get_arc_reduced_eqs( 
                localIdx= len( lastArcParams ), 
                nMatx= nMatx, 
                rightSide= rightSide,
                save= save
            )
        log_memory( memoryLog, 'reduced equations saved', iteration )

        
    ### CHECKED (Size is correct) 
    # TODO: Will need to be altered if apriori info is considered. 
    def get_arc_normal_eqs( 
        self,
        arcState: NDArray,
        iteration: int
        ) -> tuple[ NDArray, NDArray ]:
        
        # Update reference environment with converged arc parameters.
        self.make_arc_environment( 
            initialState= arcState,
            iteration= iteration 
        )

        # Get arc-global parameter set. 
        arcGlobalParameterSet, _ = self.make_global_parameters(
            env= self.envRef
        )

        estimator, estimatorInput = self.make_arc_estimator(
            stateEstimate= False,
            parameterSet= arcGlobalParameterSet
        )
        # Estimate. 
        estimatorOut = estimator.perform_estimation( estimatorInput )

        assert isinstance( estimatorOut, EstimationOutput )

        # Get design matrix and final residuals.
        H = estimatorOut.design_matrix
        b = estimatorOut.final_residuals
        W = estimatorInput.weight_matrix_diagonal   # Given as a 1D arr

        # Make Normal matrix ...
        nMatx = H.T @ ( W[:, None] * H )
        # ... and right-hand side of normal equations. 
        rightSide = H.T @ ( W * b )

        return nMatx, rightSide 


    ### CHECKED ( Outputting right size )
    # TODO: Will need to be altered if apriori info is considered.
    def get_arc_reduced_eqs( 
        self,
        localIdx: int,
        nMatx: NDArray,
        rightSide: NDArray,
        save: bool= True
        ) -> None: 

        ### Split normal equations.
        # Local-local information.
        nLL = nMatx[ :localIdx, :localIdx ]
        rightL = rightSide[ :localIdx ]
        # Local-global information. 
        nLG = nMatx[ :localIdx, localIdx: ]
        rightG = rightSide[ localIdx: ]
        # Global-global information. 
        nGG = nMatx[ localIdx:, localIdx: ]

        # Cholesky decomposition for inverse.
        nLLDec = cho_factor( nLL )

        # Reduced normal equations.
        # Cho solve does equivalent of nLL^-1 @ nLG and rightL
        nRed = nGG - nLG.T @ ( cho_solve( nLLDec, nLG ) )
        rightRed = rightG - nLG.T @ ( cho_solve( nLLDec, rightL ) )

        # Save to file. 
        if save:
            np.savez( 
                file= self.arcDir + ARCNORMALEQS, 
                nLL= nLL, nLG= nLG, rightL= rightL,     # Local elements
                nRed= nRed, rightRed= rightRed          # Reduced elements
            )

