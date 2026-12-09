### Local imports.
from src.estimation.estimator_class import estimatorClass
from src.environment.environment import environmentClass
from src.observations.observation_class import \
    ObservationModelSettings, ObservationCollection

### Tudat Imports.
from tudatpy import estimation, dynamics
from tudatpy.estimation.estimation_analysis import \
    EstimationInput, estimation_convergence_checker, Estimator
from tudatpy.dynamics.parameters_setup import \
    create_parameter_set, initial_states


### Library imports. 
from typing import Sequence
import numpy as np

class multiArcEstimator( ):
    def __init__(
        self, 
        envReal: environmentClass,      # TODO: Might not be necessary.
        envRef: environmentClass, 

        observationModelSettings: Sequence[ ObservationModelSettings ],
        observationCollection: ObservationCollection,
    ) -> None: 

        self.envRef = envRef

        self.observationModelSettings = observationModelSettings
        self.observationCollection = observationCollection

    def get_arc( self, arcPath: str ): pass

        # Get epochs for arc.


        # Get observation values for arc.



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

    def initial_states(
        self,
        perArcIterations: int= 5,
        perArcNoImprove: int= 3,
        aprioriCov: bool | int= False,
    ):
        ### Estimate initial states per arc with static gravity field.
        # Per arc estimation parameters.  
        arcEstParameters = initial_states(
            propagator_settings= self.envRef.arcPropagationSettings,
            bodies= self.envRef.systemOfBodies
        ) 
        arcParameterSet = create_parameter_set(
            parameter_settings= arcEstParameters,
            bodies= self.envRef.systemOfBodies
        )
        arcEstimator = Estimator(
            bodies= self.envRef.systemOfBodies,
            estimated_parameters= arcParameterSet,
            observation_settings= self.observationModelSettings,
            propagator_settings= self.envRef.arcPropagationSettings,
            integrate_on_creation= False
        )

        if aprioriCov:
            self.initial_states_apriori( )
        else: self.arcAprioriCovMatx = []

        # Per estimation settings. 
        arcEstSettings = EstimationInput(
            observations_and_times= self.observationCollection,
            convergence_checker= estimation_convergence_checker(
                maximum_iterations= perArcIterations,
                number_of_iterations_without_improvement= perArcNoImprove
            ),
            apply_final_parameter_correction= True,
            inverse_apriori_covariance= self.arcAprioriCovMatx
        )
        arcEstSettings.define_estimation_settings(
            print_output_to_terminal= True,
            save_design_matrix= False,
        )

        ### Apply initial states per arc.
        # Perform estimation and apply initial states. 
        self.arcEstOutput = arcEstimator.perform_estimation(
            estimation_input= arcEstSettings
        )

        #self.envRef.spacecraftInitialStates

    def arc_elements(
        self
    ): pass
        ### Single-iteration state and gravity estimate for arc with converged
        ### state values. 

        ### Extract design and weight matrix and resiuals. 

        ### Per arc normal matrix and right-hand side vector. 

    def local_global_split( self ): pass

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



