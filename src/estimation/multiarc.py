### Local imports.
from src.auxiliary.file_structure import *

from src.observations.observation_class import \
    merge_observations, ObservationCollection, observationsClass
from src.observations.n_way_doppler import \
    oneWayDopplerObservationsClass


from src.estimation.analysis import REALHARMONICS

from src.environment.environment import \
    environmentClass, ARCPREFIX, make_dependent_variables, match_name_body
from src.environment.moon_environment import moonEnvironment
from src.estimation.input import yamlInput, date_to_seconds, OBSTYPES
from src.bodies.bodies import spacecraft, groundStation
from src.environment.harmonics_class import harmonicsClass, pyshtoolsClass

### Tudat Imports.
from tudatpy.interface import spice
from tudatpy import estimation, dynamics
from tudatpy.estimation.estimation_analysis import \
    EstimationInput, estimation_convergence_checker, Estimator
from tudatpy.dynamics.parameters_setup import \
    create_parameter_set, initial_states
from tudatpy.dynamics.propagation import SingleArcSimulationResults

from tudatpy.estimation.observations.observations_processing import \
    observation_parser
from tudatpy.util import result2array 


### Library imports. 
from typing import Sequence
import numpy as np
from numpy.typing import NDArray



def get_arc_bounds( arcDir: str ):

    return np.loadtxt( fname= arcDir + ARCBOUNDS )




class multiArcEstimator( ):
    def __init__(
        self, 
        inputData: yamlInput,
        runDir: str,               # Set path
        #parameter: list[ str | dict ],     # Parameter
        #runNum: int,
        #value, 
    ) -> None: 

        self.inputData = inputData
        self.runDir = runDir

        spice.load_standard_kernels()
    
    ### CHECKED
    def parse_input( self ):
    
        # Deep copy input data. 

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
        arcDir: str | None = None ) -> environmentClass:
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

        # End epoch.
        endEpoch = self.estimationProperties[ 'start_epoch' ] + date_to_seconds(
            date= self.estimationProperties[ 'total_len' ]
        )

        match envType:
            case 'global': 
                arcLength = envProperties[ 'arc_len' ]
                startEpoch  = self.estimationProperties[ 'start_epoch' ]
                endEpoch    = self.estimationProperties[ 'start_epoch' ] + date_to_seconds(
                            date= self.estimationProperties[ 'total_len' ]
                        )
            case 'arc': 
                assert arcDir is not None
                arcLength   = 0.0
                startEpoch, endEpoch = get_arc_bounds( arcDir= arcDir )
            case _:
                raise ValueError(
                    f'envType not recognized. Must be "global" or "arc". Got: {envType}'
                )
        
        # Check central body and match environment creation. 
        match self.centralBody:
            case 'Moon':
                return moonEnvironment(
                    level= envProperties[ 'level' ],
                    harmonicsMaxDegree= envProperties[ 'degree' ],
                    simStartEpoch= startEpoch,
                    simEndEpoch= endEpoch,
                    timeStep= envProperties[ 'step' ],
                    arcLength= arcLength,

                    spacecrafts= self.scList,
                    groundStations= self.gsList,

                    customHarmonicsBool= envProperties[ 'custom_flag' ],
                    customHarmonicsFile= envProperties[ 'custom_file' ],

                    skipArcCheck= True
                )
            #case 'Mars': ...
            case _: raise ValueError(
                f"Environment central body not recognized: {self.centralBody}"
            )


    ### CHECKED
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


    ### CHECKED
    def simulate_reality( self, save: bool= True ):

        # Make spacecraft and ground stations. 
        self.make_spacecraft()
        self.make_ground_stations()

        # Make reality environment and settings. 
        self.envReal = self.make_environment( 
            envType= 'global', envProperties= self.envRealProperties )
        self.envReal.make_propagation_settings(
            dependentVariables= make_dependent_variables(
                mainSpacecraftName= self.scList[0].name,
                centralBodyName= self.envReal.frameOriginBody,
                extraVariables= None
            ),
            keepEnvironment= True,
        )
        # Simulate reality.
        self.envReal.propagate_global()
        # Save propagation and harmonics. 
        if save: 
            self.envReal.save_per_arc_propagation( runDir= self.runDir )
            self.save_environment_harmonics( env= self.envReal, runDir= self.runDir,
                nameCsv= 'real_harmonics.csv', nameMap= 'real_harmonics_map.png' 
                )


    ### CHECKED 
    def make_observations( self, env: environmentClass ) -> tuple:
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

        if save: 
            assert isinstance( obsMerged, observationsClass )
            obsMerged.save_per_arc_observations( 
                runDir= self.runDir, lightTimeMargin= self.obsMargin 
            )



class perArcEstimator ( multiArcEstimator ):

    def __init__(
        self, 
        inputData: yamlInput, 
        arcDir: str
        ) -> None:

        self.inputData = inputData
        self.arcDir = arcDir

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





    def make_arc_environment( self, stateOffset: NDArray ): 

        # Make spacecraft and ground stations.
        self.make_spacecraft()
        self.make_ground_stations()

        # Make arc-wise reference environment. 
        self.envRef = self.make_environment( 
            envProperties= self.envRefProperties,
            envType= 'arc',
            arcDir= self.arcDir
        )

        # Get offset initial states.
        offsetArcInitialState = self.get_arc_offset_initial_state(
            stateOffset= stateOffset
        )

        # Make reference environment propagation settings. 
        self.envRef.make_propagation_settings(
            dependentVariables= make_dependent_variables(
                mainSpacecraftName= self.scList[0].name,
                centralBodyName= self.envRef.frameOriginBody,
                extraVariables= None
            ),
            importInitialStates= True,
            initialStatesArray= offsetArcInitialState
        )

    def make_arc_parameters( 
        self, 
        arcParametersExtra: list | None= None ):

        # Initial state parameter (mandatory)
        arcParameters = dynamics.parameters_setup.initial_states(
            propagator_settings= self.envRef.arcPropagationSettings,
            bodies= self.envRef.systemOfBodies
        )

        if arcParametersExtra: arcParameters.extend( arcParametersExtra )

        arcParameterSet = dynamics.parameters_setup.create_parameter_set(
            parameter_settings= arcParameters,
            bodies= self.envRef.systemOfBodies
        )

        return arcParameterSet

    def get_arc_observations( self ):

        return ObservationCollection.load_from_binary( self.arcDir + OBSARC ) # type: ignore

    def make_arc_estimator( 
        self,
        ): 

        # Make merged observations.
        obsMerged, _ = self.make_observations( env= self.envRef )

        # Compare observations.
        simulatedArcObs = obsMerged.simulate_observation() 

        # Extract model settings for estimator. 
        assert isinstance( obsMerged, observationsClass )
        obsModelSettings = obsMerged.observationModelSettings
    
        # Get parameters.
        arcParameterSet = self.make_arc_parameters()

        # Get arc observations. 
        arcObsCollection = self.get_arc_observations() 

        assert isinstance( arcObsCollection, ObservationCollection )
        print( arcObsCollection.get_observations()[0] )

        # Make estimator. 
        estimator = Estimator(
            bodies= self.envRef.systemOfBodies,
            estimated_parameters= arcParameterSet,
            observation_settings= obsModelSettings,
            propagator_settings= self.envRef.arcPropagationSettings
        )

        # Make estimator input.
        estimatorInput = EstimationInput(
            observations_and_times= arcObsCollection,
            convergence_checker= estimation_convergence_checker(
                maximum_iterations= self.maxIterations,
                minimum_residual_change= self.minResidualChange
            ),
            inverse_apriori_covariance= [],
            apply_final_parameter_correction= True
        )

        # Define estimator settings.
        estimatorInput.define_estimation_settings(
            print_output_to_terminal= True,                 # These two can be made into inputs. 
            condition_number_warning_each_iteration= True, # These two can be made into inputs. 
            save_design_matrix= True,
        )

        return estimator, estimatorInput
        
    def estimate_arc_state( self ):

        # Make estimator and input.
        estimator, estimatorInput = self.make_arc_estimator()

        # Run estimation. 
        estimationOutput = estimator.perform_estimation(
            estimation_input= estimatorInput
        )

        return estimationOutput

    def run_per_arc_estimate( self, save: bool= True ):
        
        # Reference environment. 
        self.make_arc_environment( 
            stateOffset= self.estimationProperties['state_offset']
        )

        # Run estimation.
        estimationOutput = self.estimate_arc_state()

        if save: estimationOutput.save_to_binary( self.arcDir + ESTIMATEARCOUT ) # type: ignore

        





    
    

    def arc_wise_normal_eq_elements(
        self
    ): pass
        ### Single-iteration state and gravity estimate for arc with converged
        ### state values. 

        ### Extract design and weight matrix and resiuals. 

        ### Per arc normal matrix and right-hand side vector. 

    def local_global_decompose( self ): pass

        ### Take single-arc elements.

        ### Split into local and global terms. 

    def reduce_arc_elements( self ): pass

        # Take single arc split terms. 

        # Return reduced form. 

    def global_elements( self ): pass

        # Take reduced form arc elements. ( list of arrays )

        # Return global normal equation elements. 

    def global_solve( self ): pass

        # Take global normal equation elements. 

        # Solve for global parameter correction.

        # Solve for per-arc initial state correction.

        # Return correction and global covariance. 

    def update( self ): pass

        # Update global parameters.

        # Update per-arc initial state parameters. 

        # Check convergence.




    def initial_states_apriori( 
        self,
        positionSigma: float= 1e6,
        velocitySigma: float= 1.0
        ):

        # Repeated set of initial state diagonal values.
        posDiag = [ 1/positionSigma**2 ] * 3
        velDiag = [ 1/velocitySigma**2 ] * 3
        posDiag.extend( velDiag )

        posVelDiag = np.array( posDiag )

        # Number of arcs and spacecraft for initial state values. 
        stateTiles = len( self.envRef.spacecrafts ) * self.envRef.arcNumber  
        stateDiag = np.tile( A= posVelDiag, reps= stateTiles )

        self.arcAprioriCovMatx= np.diag( stateDiag )


    