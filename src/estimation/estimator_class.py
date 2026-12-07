
### Tudat imports. 
from tudatpy import dynamics
from tudatpy import estimation

from tudatpy.estimation.estimation_analysis import CovarianceAnalysisInput

from tudatpy.estimation.observations.observations_processing import \
    observation_parser
from tudatpy.estimation.observations import \
    ObservationCollection
    
### Local imports. 
from src.environment.environment import environmentClass 
from src.observations.observation_class import \
    merge_observations, observationsClass, ObservationModelSettings
from src.estimation.analysis import ANALYSISFILE, RESIDFILE, ERRFILE


### External imports.
import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing import Sequence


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

def get_error_block_lines( filePath: str, blockName: str= "Block B",
                           divider: str= "#--- ") -> list[str] :
    """Returns the data lines of one block in a file with '# --- <name> ---' dividers.

    Args:
        filePath (str): Path of the file.
        blockName (str): Text identifying the block's divider line. Defaults to "Block B".
        divider (str): Start of every divider line. Defaults to "# ---".

    Returns:
        list[str]: Data lines of the block, without comments or blank lines.

    Raises:
        ValueError: If the block is missing or empty."""
    
    lines, inBlock = [], False
    with open( filePath ) as file:
        # Line by line. 
        for line in file:
            # Check when divider occurs. 
            if line.startswith( divider ):
                # Check if we're in the requested block. 
                if inBlock:                       
                    break
                # Check if requested block starts. 
                inBlock = blockName in line      
                continue
            # If no divider, checks if in desired block and takes line.
            if inBlock and line.strip() and not line.startswith( "#" ):
                lines.append( line )
    # Error for no lines available. 
    if not lines:
        raise ValueError( f"No data found for '{blockName}' in {filePath}" )
    return lines

def kaula_power_rule ( maxDegree: int,
                       kaulaParam: float= 10**-5 ):
    """Calculates the rms per degree according to the Kaula power rule.
    Starts at degree 2. """
    
    # Array of degrees considered. 
    degrees = np.arange( 2, step= 1, stop= maxDegree+1 )

    # Sigma values. 
    sigmaVals = np.array( [ kaulaParam/degree**2 for degree in np.arange( 
        2, stop= maxDegree + 1, step= 1, dtype= int ) ] ) 
    # Sigma squared values. 
    sigmaSqrdVals = sigmaVals**2

    return degrees, sigmaVals, sigmaSqrdVals

class estimatorClass ():
    def __init__(
        self,
        envReal: environmentClass,
        envRef: environmentClass,

        degreeEstimated: int= 5,

        maximumIterations: int= 10,
        maximumResidual: float= 0.0,
    ) -> None:

        # Avoids conflicting systemOfBodies between environments. 
        if envReal is envRef:
            raise ValueError( "envReal and envRef must be separate instances." )
        
        self.envReal   = envReal
        self.envRef  = envRef

        if degreeEstimated <= 2: raise ValueError(
            f"Estimated degree below minimum: {degreeEstimated} should be > 2."
        )
        else: self.harmonicsDegreeEstimated = degreeEstimated
        
        self.maxIterations = maximumIterations
        self.maxResidual = maximumResidual

    # TODO: Possibly deprecated. 
    def propagate_reality ( 
        self,
        dependentVariables: list= [],
        ):
        '''Propagate reality and initialize propagation settings for a priori
        information. Optionally adds dependent values to save for the reality 
        propagation.
        Args:
            dependentVariables (list): List of dependent variable settings.
        '''

        ### Propagate reality 
        self.envReal.make_propagation_settings(
            dependentVariables= dependentVariables,

            keepEnvironment= True,
        )

        # Save propagation results. 
        self.envReal.propagate()

    def set_initial_state_offset(
        self,
        initialStateOffset: ArrayLike= np.zeros(6),
        dependentVariables: list= []
    ) -> None:
        '''Adds an initial state offset to the a priori information. Optionally
        , adds dependent variables to a priori propagation.
        Args:
            initialStateOffset (NDArray): Numpy array of initial state offset. 
            Assumes state offset is the same for all spacecraft. Given in SI
            and formatted as (m, m, m, m/s, m/s, m/s).
            dependentVariables (list): List of dependent variable settings.'''

        # Match initial state offset to number of spacecraft. 
        initialStateOffset = np.tile( initialStateOffset, 
                                      len( self.envReal.spacecrafts ) )

        # Create empty initialStatesArray.
        initialStatesArray = np.empty( ( 0 , np.size( initialStateOffset ) ) )
        
        # Reality states (Single arc)
        realStates = self.envReal.get_states()[0]
        
        # Find states at initial arctimes. (Or closest time)
        # NOTE: This will for sure be a source of error if they mismatch!!
        referenceArcs = self.envRef.arcNumber
        # If reference environment is multi-arc. 
        if referenceArcs > 1: 

            for arc in range( self.envRef.arcNumber ):
                    
                arcStartEpoch = self.envRef.arcEpochs[ arc ]
                arcStartIndex = ( np.abs( realStates[:,0] - arcStartEpoch )).argmin()
                arcStartState = realStates[ arcStartIndex, 1: ] + initialStateOffset

                """ print( realStates[ arcStartIndex, 1: ] )
                print( arcStartState ) """

                initialStatesArray = np.vstack( ( initialStatesArray, arcStartState ) )

        else: 
            # If reference environment is single-arc
            initialStatesArray = realStates[ 0, 1: ] + initialStateOffset
        
        ### Estimation environment settings. 
        self.envRef.make_propagation_settings(
            dependentVariables= dependentVariables,
            
            importInitialStates= True,
            initialStatesArray= initialStatesArray
        )

    # TODO: Possibly deprecated. 
    def set_simulation_time( self, simTime: float ):
        '''Will give a new value to the simEndEpoch time of associated
        environments. NOTE: It is necessary to remake propagation settings after 
        this.
        
        ### Args:
            simTime (float): New simulation time, given in seconds. '''

        newEndEpoch = self.envReal.simStartEpoch + simTime

        # Give new attribute value.
        self.envReal.simEndEpoch = newEndEpoch
        self.envRef.simEndEpoch = newEndEpoch


    def make_observations ( 
        self,
        observationsList: list[ observationsClass ],
        weighObservations: bool= False,
        ):

        ### Simulate observations. 
        # Converts to merged observations class.
        self.observations = merge_observations(
            observationList = observationsList
            )

        # Simulates observations. 
        self.observationCollection = self.observations.simulate_observation()

        if weighObservations:
            # Iterates through observation objects 
            for observations in observationsList:
                if observations.weightSigma > 0:
                    # Sets observation weight from class attributes. 
                    self.observationCollection.set_constant_weight(
                        weight= 1 / (observations.weightSigma)**2,
                        observation_parser= observation_parser(
                            link_ends= observations.linkEndIds
                        )
                    )
            
    def make_estimation ( 
            self,
            observationModelSettings: Sequence[ ObservationModelSettings ],
            observationCollection: ObservationCollection,
            printEstimationOutput: bool= True,
            aprioriCov: bool | int = False,
            saveDesignMatrix: bool= False,
            kaulaParam: float= 10**-5
    ):
        ''' Sets up and runs the parameter estimation on the reference
        environment.

        Estimated parameters:
            - Initial states of all spacecraft, for every arc.
            - Central body spherical harmonic coefficients up to
              self.harmonicsDegreeEstimated: C from degree 2, order 0 and
              S from degree 2, order 1.
        If self.harmonicsDegreeEstimated is larger than the reference
        environment's maximum degree, it is lowered to that maximum (with a
        warning) and the attribute is overwritten.

        Args:
            observationModelSettings (Sequence[ObservationModelSettings]):
                Observation models used by the estimator.
            observationCollection (ObservationCollection): Observations and
                times to fit.
            printEstimationOutput (bool): If True, prints estimation progress
                and condition number warnings each iteration. Defaults to True.
            aprioriCov (bool | int): If truthy, builds the inverse a priori
                covariance with a Kaula rule (self.get_apriori_invCovMatx) and
                applies the a priori parameter deviation. Defaults to False.
            saveDesignMatrix (bool): If True, the design matrix is saved in
                the estimation output. Defaults to False.
            kaulaParam (float): Kaula rule scale factor, used only when
                aprioriCov is truthy. Defaults to 1e-5.

        Returns:
            None. Results are stored in self.estimationOutput.

        Examples:
            >>> estimator.make_estimation(
            ...     observationModelSettings= obsModelSettings,
            ...     observationCollection= obsCollection,
            ...     aprioriCov= True,
            ...     kaulaParam= 1e-5,
            ... )
            >>> estimator.estimationOutput.parameter_history[ :, -1 ]
        '''

        ### Estimation parameters.
        # Initial state. 
        estimationParameters = dynamics.parameters_setup.initial_states(
            propagator_settings= self.envRef.arcPropagationSettings,
            bodies= self.envRef.systemOfBodies
        )

        # Uses input max degree if passed.
        if self.harmonicsDegreeEstimated: 
            # Checks that input degree is not higher than available in environment. 
            if self.harmonicsDegreeEstimated > self.envRef.harmonicsMaxDegree:
                print("WARNING!: Requested degree larger than reference.\n"\
                "Using reference degree instead...")
                estimatedDegreeOrder = self.envRef.harmonicsMaxDegree
                self.harmonicsDegreeEstimated = estimatedDegreeOrder
            else: 
                estimatedDegreeOrder = self.harmonicsDegreeEstimated
        

        # Harmonic coefficients. 
        estimationParameters.append( dynamics.parameters_setup.spherical_harmonics_c_coefficients (
            body= self.envRef.frameOriginBody,
            maximum_degree= estimatedDegreeOrder,
            maximum_order= estimatedDegreeOrder,
            minimum_degree= 2,
            minimum_order= 0 
        ) )
        estimationParameters.append( dynamics.parameters_setup.spherical_harmonics_s_coefficients (
            body= self.envRef.frameOriginBody,
            maximum_degree= estimatedDegreeOrder,
            maximum_order= estimatedDegreeOrder,
            minimum_degree= 2,
            minimum_order= 1 
        ) )

        ### Create parameter set. 
        parameterSet = dynamics.parameters_setup.create_parameter_set(
            parameter_settings= estimationParameters,
            bodies= self.envRef.systemOfBodies
        )

        ### Create estimator.
        estimator = estimation.estimation_analysis.Estimator(
            bodies= self.envRef.systemOfBodies,
            estimated_parameters= parameterSet,
            observation_settings= observationModelSettings,
            propagator_settings= self.envRef.arcPropagationSettings,
            integrate_on_creation= False
        )

        if aprioriCov:
            self.get_apriori_invCovMatx( kaulaParam= kaulaParam )
        else: self.aprioriCovMatx = []

        # Estimator settings.
        estimatorSettings = estimation.estimation_analysis.EstimationInput(
            observations_and_times= observationCollection,
            convergence_checker= estimation.estimation_analysis.estimation_convergence_checker(
                maximum_iterations= self.maxIterations,
                minimum_residual_change= self.maxResidual
            ),
            inverse_apriori_covariance= self.aprioriCovMatx,
            apply_apriori_parameter_deviation= aprioriCov # type: ignore
        )

        estimatorSettings.define_estimation_settings(
            print_output_to_terminal= printEstimationOutput,
            condition_number_warning_each_iteration= printEstimationOutput,
            save_design_matrix= saveDesignMatrix,

        )
        

        ### Perform parameter estimation.
        self.estimationOutput = estimator.perform_estimation(
            estimation_input= estimatorSettings
        )

    # NOTE: Might need a refactor. 
    def get_observations(
            self,
            observations: observationsClass,
    ) -> tuple:
        """Returns simulated observations for the requested transmitter.
        Args:
        - observations (observationsClass): Observations object.
        Returns: 
        - values (NDArray): Array with observation values.
        - epochs (NDArray): Array with observation epochs. """

        # Checks if observations have been produced.
        if not hasattr( observations, "simulatedObservations"):
            print(" WARNING: No observations simulated for this object!\n")
            return None, None

        values, epochs = observations.get_observations() 

        return values, epochs 

    def get_apriori_invCovMatx( 
        self,
        kaulaParam: float,
        positionSigma: float= 1e6,
        velocitySigma: float= 1.0
    ) -> None: 
        '''Generates an a priori inverse covariance matrix for use in estimation. 
        Uses Kaula rule to create the matrix and applies position and velocity
        uncertainty values (Sigma).
        
        '''
        # Repeated set of initial state diagonal values.
        posDiag = [ 1/positionSigma**2 ] * 3
        velDiag = [ 1/velocitySigma**2 ] * 3
        posDiag.extend( velDiag )

        posVelDiag = np.array( posDiag )

        # Number of arcs and spacecraft for initial state values. 
        stateTiles = len( self.envRef.spacecrafts ) * self.envRef.arcNumber  
        stateDiag = np.tile( A= posVelDiag, reps= stateTiles )

        # Kaula rule for coefficients up to degree. 
        degrees, _, stokesSigmaSqrd = kaula_power_rule(
            maxDegree= self.harmonicsDegreeEstimated,
            kaulaParam= kaulaParam
        )

        # Create diagonals for cosine and sine coefficients. 
        # Assumes minimum degree 2. 
        cosDiag = []
        sinDiag = []
        # Sweeps from degree 2 to estimated degree. 
        for i in range( len( degrees ) ):
            cosDiag.extend( [ 1/stokesSigmaSqrd[i] ] * ( 3 + i ) )
            sinDiag.extend( [ 1/stokesSigmaSqrd[i] ] * ( 2 + i ) )

        cosDiag.extend( sinDiag )
        stokesDiag = np.array( cosDiag )

        self.aprioriCovMatx= np.diag( 
            np.append( arr= stateDiag, values= stokesDiag ))

    def get_final_estimates( self ):
            """Isolates final parameters from estimation. Splits into initial states,
            cosine coefficients and sine coefficients (...)."""
    
            finalParameters = self.estimationOutput.final_parameters
    
            # Index of last estimated state element.
            initialStateIdx = 6 * ( len(self.envRef.spacecrafts) * 
                                   self.envRef.arcNumber )
    
            # Index for last cosine and sine coefficients. 
            cosIdxSolo, sinIdxSolo = get_coefficient_index ( degree= self.harmonicsDegreeEstimated )
            cosineCoeffIdx = initialStateIdx + cosIdxSolo
            sineCoeffIdx = cosineCoeffIdx + sinIdxSolo
    
            # Isolates specific estimate results. 
            initialStates = finalParameters[:initialStateIdx]
            estimatedCosineCoeffs = finalParameters[initialStateIdx:cosineCoeffIdx]
            estimatedSineCoefffs = finalParameters[cosineCoeffIdx:sineCoeffIdx]
    
            # Re-formats initial states into a per-arc format.
            # (Each arc is a row of the array)
            nSC = len( self.envReal.spacecrafts )
            nArcs = self.envRef.arcNumber
            initialStateInRows = np.reshape( initialStates, (nSC * nArcs, 6) )
            initialStatePerArc = np.hstack( [initialStateInRows[i*nArcs:(i+1)*nArcs] for i in range(nSC)] )
    
    
            return initialStatePerArc, estimatedCosineCoeffs, estimatedSineCoefffs

    def get_formal_error( self ):
        return self.estimationOutput.formal_errors

    def get_correlation_matrix( self ):
        return self.estimationOutput.correlations

    def get_residuals( self ):
        return self.estimationOutput.final_residuals

    def save_estimation_object( self, filePath: str ):
        self.estimationOutput.save_to_binary(  # type: ignore
            path= filePath 
        )

    def save_residuals( 
        self, 
        obsList: list[ observationsClass ],
        fileDir: str,
        fileName: str= RESIDFILE,
        ) -> None:

        # Starter list of header names. 
        names = [ 'epoch' ]

        residuals = self.get_residuals()
        residIndx = 0
        epochs = np.zeros(1)
        
        # Checks largest set of observations.. 
        largestObs = max( obsList, key= lambda obs: np.size( obs.times ) )
        # Saves largest set size and observation times. 
        largestSize = np.size( largestObs.times ); epochs = largestObs.times
        
        # Initialize formatted residuals array. 
        resFmted = np.full( shape= ( ( largestSize ), len( obsList )+1 ),
                            fill_value= np.nan )

        # Assigns first column to epochs. 
        resFmted[ :,0 ] = largestObs.times
         
        for column, obs in enumerate( obsList ):
            # Adds observable name to header.
            names.append( obs.name )

            # Residuals of observation.
            obsResiduals = residuals[ 
                residIndx: ( residIndx + len( obs.times ) ) ]
            residIndx += len( obs.times )

            # Indices of available observations.
            # NOTE: Assumes intervals are always multiples of one another. 
            # (Grid)  
            availbleIdx = np.nonzero( np.isin( epochs, obs.times ) )

            # Assigns observations to matching value and column.
            resFmted[ availbleIdx, column+1 ] = obsResiduals

        # Formatted header.
        widths = [ 14 ] + [ 26 ] * len( obsList )
        header = ','.join( 
            f"{name:>{width}}" for name, width in zip( names, widths ) ) 
        # Format list for np.savetxt. 
        fmt = [ '%16.2f' ] + [ '%26.17e' ] * len( obsList )

        np.savetxt( 
            fname= fileDir + fileName, 
            header= header,
            X= resFmted,
            fmt= fmt 
        )

    def save_design_matrix( self, filePath: str ):
        np.savetxt(
            fname= filePath,
            X= self.estimationOutput.design_matrix
        )


    # TODO: Might need a refactor. 
    def save_estimation_analysis( 
            self, 
            fileDir: str, 
            obsList: list[ observationsClass ],
            resFile: str= RESIDFILE,
            errFile: str= ERRFILE, 
            corrFile: str= "correlation",
            corrSymm: bool= True,
        ) -> None:
        """Saves formal errors resulting from propagation. Takes in file directory
        and (Optional) file name.
        Args:
            fileDir (str):    String containing individual run results file directory.
            fileName (str):   OPTIONAL. Formal errors file name. Requires file extension. Defaults to "formal_errors.csv". 
            corrFile (str): OPTIONAL. Correlation matrix file. No file extension. Defaults to "correlation".  
            fullCorrMatx (int): =1 for saving full correlation matrix. WARNING: Can be memory intensive. Accepts 1 or 0. 
        """
        
        print( "Saving estimate results...")
        # Get formal errors.
        formalErrors = self.get_formal_error()

        ### Save residuals. 
        self.save_residuals(
            obsList= obsList,
            fileDir= fileDir,
            fileName= resFile
        )
        

        ### Separate errors ( State - Harmonics - etc. )
        # TODO: Atomize this like for saving residuals. 
        ### Add additional splits here when estimating additional parameters.
        # Auxiliary values.
        spacecraftNum   = len( self.envRef.spacecrafts )
        arcNum          = self.envRef.arcNumber
        cosIndx, sinIndx= get_coefficient_index( self.harmonicsDegreeEstimated )
        harmonicsIndx   = sum( [ cosIndx, sinIndx ] )

        # Number of individual estimated parameters. 
        initialStateEstimatedParams = spacecraftNum * arcNum * 6
        # Separated initial state estimate error. 
        initialStateError = np.reshape( 
            formalErrors[:initialStateEstimatedParams], 
            ( arcNum, 6*spacecraftNum ) )
        

        # Harmonic formal error and residuals. 
        harmonicsError  = formalErrors[ 
            initialStateEstimatedParams:
            (initialStateEstimatedParams + harmonicsIndx) 
        ]
        

        # Cosine formal errors and residuals.  
        cosineErrors    = harmonicsError[ :cosIndx ]

        # Sine formal errors ( 
        sineErrors      = np.zeros( cosIndx )

        # =0 where not estimated
        orders  = np.array( [ order for degree in range( 
                            2, self.harmonicsDegreeEstimated + 1 )
                            for order in range( degree + 1 ) ] )
        degrees = np.array( [ degree for degree in range( 
                            2, self.harmonicsDegreeEstimated + 1 )
                            for _ in range( degree + 1 ) ] )
        sineErrors[ orders != 0 ] = harmonicsError[cosIndx:]

        # Match data format for saved harmonics.
        harmonicsFormalErr = np.column_stack(
            [ degrees, orders, cosineErrors, sineErrors ]
        )

        ### Save values to file.
        description = (
            "----- Estimation analysis. -----\n" 
            "- Block A: Initial state formal error. Each row corresponds to a \n" 
            "single arc's initial estimate. The values are ordered by a \n" 
            "spacecraft-by-spacecraft arrangement. For n-spacecrafts \n" 
            "Columns: x_1, y_1, z_1, Vx_1, Vy_1, Vz_1, x_2, (...), Vy_n, Vz_n\n"
            "- Block B: Harmonic coefficient formal error. Columns:\n" 
            "1: Degree, 2: Order, 3: Cosine coeff. formal error \n" 
            "4: Sine coeff. formal error.\n" 
            "- Block C: Initial state residuals. Each row shows the initial state\n" 
            "residuals of all spacecraft. Ordered the same way as in block A. \n" 
            "- Block D contains the initial state residuals for the harmonic\n" 
            "coefficients. Ordered in the same way as in block A. \n\n"
        )
        with open( fileDir + errFile, "w" ) as file:
            # Write description
            for line in description.splitlines():
                file.write( f"#{line}\n")

            # Write state errors.
            file.write("#--- Block A ---\n")
            np.savetxt( file, initialStateError, fmt= "%23.16e", 
                       delimiter= ",")

            # Write harmonics errors.
            file.write("#--- Block B ---\n")
            np.savetxt( file, harmonicsFormalErr, fmt= [ "%5i", "%5i", "%26.16e", "%26.16e" ], 
                       delimiter= ",")



        ### Covariance matrix saving. 
        # Get covariance matrix. 
        correlation = self.get_correlation_matrix()
        # Size of correlation matrix. 
        size = np.shape( correlation )[0]
        
        if not corrSymm: 
            # Saves full correlation matrix if not symmetrical. 
            np.savez_compressed( file= fileDir + corrFile,
                halfMatx= correlation, size = size )
        else:
            # Saves only half matrix. 
            rows, cols = np.triu_indices( size )
            np.savez_compressed( file= fileDir + corrFile,
                halfMatx= correlation[ rows, cols ], size = size )

    def load_results( self, filePath: str ):
        self.estimationOutput.load_from_binary( # type: ignore
            path= filePath
        )

    def design_matx_size( 
        self, 
        observationsList: list[ observationsClass ],
        warningLim: int= 100 
        ) -> tuple[ int, int ]:
        """Computes the size of the design matrix and warns if it is large.

        Rows are the total number of observations. Columns are the estimated
        parameters: 6 initial state components per spacecraft per arc, plus
        the spherical harmonic coefficients from degree 2 upward.

        Args:
            observationsList (list[observationsClass]): Observation sets. Each
                contributes len( obs.times ) rows.
            warningLim (int): Prints a warning when rows*cols exceeds this.
                Defaults to 100.

        Returns:
            tuple[int, int]: Number of rows and columns of the design matrix.

        Examples:
            1 spacecraft, 2 arcs, harmonicsDegreeEstimated = 2, and two
            observation sets with 50 times each:
            >>> estimator.design_matx_size( [ obsA, obsB ] )
            (100, 17)
        """
        
        # Sum of estimation parameters.
        # Initial states. 
        stateParams = 6 * ( len( self.envRef.spacecrafts ) * self.envRef.arcNumber )
        # Harmonic coefficients. Assumes starting at degree 2. 
        harmonicParams =  ( self.harmonicsDegreeEstimated + 1 )**2 - 4

        # Sum of individual observations. 
        obsNum = 0
        for obs in observationsList: obsNum += len( obs.times )
            
        # Return rows and columns
        rows = int( obsNum )
        cols = int( stateParams + harmonicParams )

        # Warning
        if rows*cols > warningLim: 
            print( f'WARNING: Number of terms in design matrix: {rows*cols}')

        return rows, cols