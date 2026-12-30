# Functions shared by all environment files. 

### Tudat imports.
from tudatpy.interface import spice
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment
from tudatpy.dynamics.propagation import \
    MultiArcSimulationResults, SingleArcSimulationResults
from tudatpy.dynamics import environment_setup, propagation_setup, simulator
from tudatpy.astro import time_representation, element_conversion
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.util import result2array
from tudatpy.dynamics.propagation_setup import dependent_variable
from tudatpy.dynamics.propagation_setup.acceleration import AvailableAcceleration 

### External imports.
import numpy as np
from numpy.typing import NDArray
from typing import SupportsFloat, SupportsIndex, Sequence

### Local imports.
from src.bodies.bodies import spacecraft, groundStation, body
from src.auxiliary.file_structure import *

### Directories for models 
gravityModelsDir    = "models/gravity/"
atmoModelsDir       = "models/atmosphere/"

### Variables for models. 
# Gravity 
GGRX1200A           = gravityModelsDir + "gggrx_1200a_formatted.csv"
GGRX1200L           = gravityModelsDir + "gggrx_1200l_formatted.csv"
GGRX420L            = gravityModelsDir + "gggrx_420l_formatted.csv"
LP150Q              = gravityModelsDir + "lp150q_formatted.csv"

### Overall limits for arc and simulation timespans. 
# 5 years.
MAXSPAN             = 5*365*24*60**2
# 1 day.
MINSPAN             = 24*60**2      



def convert_to_j2000(date: list):
    """
    Converts given date to seconds since J2000. 
    Args: 
        date (list): Formatted as [year, month, day] or [year, month, day, hour
        minute, seconds].
        longEpoch (bool): True if long date list. 
    Returns:
        dateJ2000 (Time): Seconds since J2000. 
    """

    if len(date) == 6:
        dateJ2000 = DateTime(
            date[0], date[1], date[2],
            date[3], date[4], date[5]
        ).to_epoch()
    elif len(date) == 3:
        dateJ2000 = DateTime(
            date[0], date[1], date[2]
        ).to_epoch()
    else: 
        raise ValueError(
            f"Date is given outside of required format."
        )

    return dateJ2000

def convert_to_date(date: float):
    '''Returns date from seconds since J2000'''
    return DateTime.from_epoch( date )

def check_timespan_limit(simStartEpoch: float, simEndEpoch: float):
        """
        Checks whether timespan is within R3-1 limits (1 day to 5 years). 
        Returns True if timespan is within limits. 
        Args:
            simStartEpoch (float): seconds since J2000 for start of simulation timespan.
            simEndEpoch (float): seconds since J2000 for end of simulation timespan. 
        """
        timeSpan = simEndEpoch - simStartEpoch
         
        if timeSpan > MAXSPAN:
            raise RuntimeError(
                f"Timespan larger than maximum:\n"
                f"User: {timeSpan} -- Max: {MAXSPAN}"
            )
        elif timeSpan < MINSPAN:
            raise RuntimeError(
                f"Timespan smaller than minimum:\n"
                f"User: {timeSpan} -- Min: {MINSPAN}"
            )
        else:
            return True

def check_arc_timespan_limit( arcLength: float, timeSpan: float ):
    """
    Checks whether arc length is within R3-1 limits (1 day to 5 years) and if 
    it is smaller than the entire simulation timespan. Returns true if so. 
    Args:
        arcLength (float): seconds since J2000 for arc length.
        timeSpan (float): seconds since J2000 for simulation timespan. 
    """

    if arcLength < MINSPAN or arcLength > MAXSPAN:
        raise RuntimeError(
            f"Arclength out of bounds:\n"
            f"Arc: {arcLength} -- Min/Max: {MINSPAN}/{MAXSPAN}"
        )
    elif arcLength > timeSpan:
        raise RuntimeError(
            f"Arc longer than simulation timespan:\n"
            f"Arc: {arcLength} -- Sim: {timeSpan}"
        )
    else:
        return True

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

# Load spice kernels and convert time epochs to seconds since J2000. 
def load_spice(simStartDate: list, 
               simEndDate: list, 
               skipTimespanCheck: bool= False):
    """
    Loads NAIF SPICE kernels with the given start and end epochs, returns 
    given epochs in seconds since J2000.
    Args:
        startEpoch (list): List of int. Represents a date written as [year, month, 
        day, hour, minute, seconds]. 
        endEpoch (list): list of int. Same representation as start epoch. 
    Returns:
        simStartEpoch (float): Time in seconds since J2000.
        simEndEpoch (float): Time in seconds since J2000.
    """
    # Load kernels
    spice.load_standard_kernels()

    # Convert given epochs to seconds since J2000.
    simStartEpoch = convert_to_j2000(
        date= simStartDate
    )
    simEndEpoch = convert_to_j2000(
        date= simEndDate
    )

    if skipTimespanCheck or check_timespan_limit(
            simStartEpoch= simStartEpoch,
            simEndEpoch= simEndEpoch
        ): pass

    return simStartEpoch, simEndEpoch

# Extract spherical harmonic coefficients from a desired body. 
def return_sh_coefficients(
    bodyName: str,
    systemOfBodies: environment.SystemOfBodies,
    maxDegree: int,
    maxOrder: int,
):
    """
    Returns the spherical harmonics coefficients for a body. 
    Args:
        bodyName (str): Name of body.
        systemOfBodies (SystemOfBodies): System of bodies used. 
        maxDegree (int): maximum desired degree for returned coefficients. 
        maxOrder (int): maximum desired order for returned coefficients.
    Returns:
        cosineCoefficients (NDArray): Array of cosine coefficients following the (i,j)=(degree,order) indexing format.
        sineCoefficients (NDArray): Array of sine coefficients following the (i,j)=(degree,order) indexing format.
    """

    # Extract singular body from system of bodies.  
    body = systemOfBodies.get(
        body_name= bodyName
    )

    # Extract gravity field model. 
    gravityFieldModel =  body.gravity_field_model

    # Check whether extracted model is not a spherical harmonics model. 
    if type(gravityFieldModel) is not environment.SphericalHarmonicsGravityField:
        raise TypeError(
            f"ERROR: Body:{bodyName} does not have a spherical harmonics model associated with it."
        )
    
    # Extracts coefficients, keeping the (i,j) = (degree,order) entry order. 
    cosineCoefficients = gravityFieldModel.cosine_coefficients[:maxDegree+1, :maxOrder+1]
    sineCoefficients = gravityFieldModel.sine_coefficients[:maxDegree+1, :maxOrder+1]

    # Extract gravitational parameter.
    gravitationalParameter = body.gravitational_parameter 

    # Extract reference radius. 
    referenceRadius = gravityFieldModel.reference_radius
    
    return cosineCoefficients, sineCoefficients, referenceRadius, gravitationalParameter

# NOTE: 
""" def make_dependent_variables( 
    mainSpacecraftName: str,
    centralBodyName: str,
    extraVariables: list[ 
        dependent_variable.SingleDependentVariableSaveSettings ] | None= None 
    ):
    '''Creates list of dependent variables. By default only adds latitude
    and longitude on the central body of the run. Additional variables must
    be fully defined according to tudatpy.dynamics.propagation_setup.dependent_variables.
    
    Args:
        mainSpacecraftName (str): Name of spacecraft to measure lat/lon of.
        centralBodyName (str): Name of central body.
        extraVariables (list[SingleDependentVariableSaveSettings]): List of additional dependent variable settings. 
    '''
    # Dependent variables list.
    dependentVariables = [
        dependent_variable.latitude(
            body= mainSpacecraftName,
            central_body= centralBodyName
        ),
        dependent_variable.longitude(
            body= mainSpacecraftName,
            central_body= centralBodyName
        ),
        # Accelerations on spacecraft. 
        dependent_variable.total_acceleration(
            body= mainSpacecraftName
        )
    ]
    # Add acceleration dependent variables for each spacecraft. 

    if extraVariables: dependentVariables += extraVariables

    return dependentVariables """


class noiseRng():
    '''Seeded generator of zero-mean Gaussian noise. The noise is generated
    once on a fixed time grid ( make_normal ) and then looked up by epoch
    ( get_noise ), so the same epoch always returns the same noise values.

    Example:
        noise = noiseRng( seed= 1000 )
        noise.make_normal(
            startEpoch= 0.0, endEpoch= 100.0, timeStep= 10.0, sigma= 1e-9 )
        noise.get_noise( 25.0 )    # Row 2, covers 20 s <= time < 30 s.

    Attributes:
        seed (int): seed of the random number generator.
        rng (np.random.Generator): numpy random number generator.
        startEpoch (float): epoch of the first noise sample. Set by make_normal.
        timeStep (float): time between noise samples. Set by make_normal.
        noise (NDArray): noise samples, with shape (nSamples, size). Set by
            make_normal.
    '''

    def __init__( self, seed: int ) -> None:
        '''Creates the random number generator.

        Args:
            seed (int): seed of the generator. The same seed gives the same noise.
        '''
        self.seed = seed
        self.rng = np.random.default_rng( seed= seed )

    def make_normal(
        self, 
        startEpoch: float,
        endEpoch: float,
        timeStep: float,
        sigma: float,
        size: int= 3, 
        ):
        '''Generates the noise samples from a zero-mean normal distribution, one
        row per time step. Calling it again overwrites the previous samples.

        Args:
            startEpoch (float): epoch of the first sample, in seconds.
            endEpoch (float): last epoch to be covered by the samples, in seconds.
            timeStep (float): time between samples, in seconds.
            sigma (float): standard deviation of the noise, in the units of the
                noisy quantity (e.g. m/s^2 for accelerations).
            size (int): number of components per sample. Defaults to 3 (x, y, z).
        '''

        nSamples = int( ( endEpoch - startEpoch ) // timeStep ) + 1

        self.startEpoch = startEpoch 
        self.timeStep = timeStep 

        self.noise = self.rng.normal(
            loc= 0.0,
            scale= sigma,
            size= ( nSamples, size )
        )


    def get_noise( 
        self, 
        time: SupportsFloat | SupportsIndex 
        ) -> NDArray[ np.float64 ] :
        '''Returns the noise sample at the given epoch. The noise is held constant
        within each time step (no interpolation). Requires make_normal to have
        been called first.

        Args:
            time (float): epoch to evaluate, in seconds. Must be a float,
                other types fail the assertion.

        Returns:
            NDArray: noise values at the given epoch, with shape (size,).

        Raises:
            ValueError: if time is before the start epoch.
            IndexError: if time is past the last generated sample.
        '''
        assert isinstance( time, float )
        
        if time < self.startEpoch: 
            raise ValueError(
                f'given time before start epoch, got: {time}\n'
                f'Start epoch: {self.startEpoch}'
            )

        # Index based off starting epoch and time step. 
        index = int( ( time - self.startEpoch ) // self.timeStep )

        return self.noise[ index, : ]
    


class environmentClass ():
    frameOriginBody = ""

    def __init__(
        self, 
        simStartEpoch: time_representation.Time,
        simEndEpoch: time_representation.Time,
        timeStep: time_representation.Time,

        spacecrafts: list[spacecraft],
        groundStations: list[groundStation],

        arcLength: float= 0.0,
        skipArcCheck: bool= False,

        level: int= 1,

        customHarmonicsBool: bool= False,
        customHarmonicsFile: str= "",
        harmonicsMaxDegree: int= 10,
        ):

        self.simStartEpoch = simStartEpoch
        self.simEndEpoch = simEndEpoch
        self.timeStep = timeStep

        self.arcLength  = arcLength
        self.skipArcCheck   = skipArcCheck

        self.level = level

        self.spacecrafts = spacecrafts
        self.groundStations = groundStations

        self.customHarmonicsBool = customHarmonicsBool
        self.customHarmonicsFile = customHarmonicsFile
        self.harmonicsMaxDegree  = harmonicsMaxDegree

        
        self.systemOfBodies: SystemOfBodies
        self.accelerationSettings: dict
        self.arcInitialEpochs = []
        # Empty noise settings.
        self.noiseSettings = {}

        # Checks multi-arc propagation.
        if arcLength != 0.0:
            if not skipArcCheck:
                # Checks arc length limits. 
                check_arc_timespan_limit(
                    arcLength= arcLength,
                    timeSpan= float(self.simEndEpoch)
                )
            # Checks if whole division for number of arcs. 
            simLen = float(self.simEndEpoch - self.simStartEpoch)
            if simLen % arcLength == 0: self.arcNumber = int( simLen // arcLength )
            else: self.arcNumber = int( simLen // arcLength + 1 )
            
            self.make_arc_epochs()
        else: 
            self.arcNumber = 1

    # SystemOfBodies creator. 
    def make_environment_bodies( self, bodies: list[str] ):
    
        # Global frame origin set to Moon. Orientation to J2000.
        frameOrigin       = self.frameOriginBody
        frameOrientation  = "J2000"

        # Body settings.
        bodySettings      = environment_setup.get_default_body_settings(
            bodies, frameOrigin, frameOrientation
        )

        # Custom spherical harmonics model. 
        if self.customHarmonicsBool:
            bodySettings.get( self.frameOriginBody ).gravity_field_settings = \
                environment_setup.gravity_field.from_file_spherical_harmonic(
                    file= self.customHarmonicsFile,
                    maximum_degree  = 420,
                    maximum_order   = 420,
                )
        # Add spacecraft to body settings. 
        for spacecraft in self.spacecrafts:
            # Empty settings. 
            bodySettings.add_empty_settings( spacecraft.name )
            # Spacecraft Mass. 
            bodySettings.get( spacecraft.name ).constant_mass = spacecraft.mass
            # If multi-arc propagation...
            if self.arcNumber > 1:
                # Empty ephemeris for spacecraft. 
                spacecraftEphemerisDict = dict()
                # Empty multi-arc ephemeris settings. 
                spacceraftEphemeris = environment_setup.ephemeris.multi_arc_ephemeris(
                    spacecraftEphemerisDict,
                    frame_origin= frameOrigin,
                    frame_orientation= frameOrientation
                )
                # Add ephemeris settings. 
                bodySettings.get( spacecraft.name ).ephemeris_settings = \
                    spacceraftEphemeris
    
        # If ground stations list is not empty adds settings to environment. 
        if self.groundStations:
            # Empty stations settings list. 
            stationsSettingsList = []
            # Iterates throught ground stations. 
            for groundStation in self.groundStations:
                # Adds station settings to list. 
                stationsSettingsList.append(
                    groundStation.ground_station_settings()
                )
        
            # Adds ground station settings to respective body. 
            bodySettings.get( groundStation.parentBody ).ground_station_settings = \
                stationsSettingsList

        # Creates system of bodies. 
        self.systemOfBodies = environment_setup.create_system_of_bodies( bodySettings )

        # If field is imported, check harmonics degree against argument. 
        if self.customHarmonicsBool:
            # Maximum index from a 1D custom cosine coefficients array. 
            cosineMaxIndex = np.size(self.get_harmonic_coefficients()[0])
            # Invert maximum cosine index equation to get max degree. 
            cosMaxDeg = np.roots( [1, 3, -( 4+2*cosineMaxIndex )])
            customHarmonicsDegree = cosMaxDeg[cosMaxDeg > 0][0]
            if customHarmonicsDegree < self.harmonicsMaxDegree:
                self.harmonicsMaxDegree = int(customHarmonicsDegree)

    # Spacecraft Initial states creator. 
    def make_spacecraft_initial_states( self ):
        """Creates cartesian states for spacecrafts in environment at the initial
        epoch. Note, this fully relies on the keplerian elements these were defined
        with. DOES NOT PROPAGATE."""
    
        spacecraftInitialStates = []

        for spacecraft in self.spacecrafts:
            # Convert from keplerian initial state (Defined in body fixed) to cartesian coords. 
            stateBodyFixed = element_conversion.keplerian_to_cartesian_elementwise(
                gravitational_parameter= self.systemOfBodies.get(
                    self.frameOriginBody).gravitational_parameter,
                semi_major_axis= spacecraft.keplerianElems['sma'],
                eccentricity= spacecraft.keplerianElems['ecc'],
                inclination= spacecraft.keplerianElems['inc'],
                argument_of_periapsis= spacecraft.keplerianElems['arg_pe'],
                longitude_of_ascending_node= spacecraft.keplerianElems['long_asc'],
                true_anomaly= spacecraft.keplerianElems['true_anom'],
            ) 

            # Transforms from body fixed to inertial. 
            stateInertial = environment.transform_to_inertial_orientation(
                state_in_body_fixed_frame= stateBodyFixed,
                current_time= self.simStartEpoch,
                rotational_ephemeris= self.systemOfBodies.get(
                    self.frameOriginBody).rotation_model
            )

            spacecraftInitialStates.append( stateInertial )

        # Flatten out state vector.
        self.spacecraftInitialStates = np.concatenate( spacecraftInitialStates,
            axis= 0 )

    # Empty propagation level selector. 
    def select_propagation_level( self ): return None

    def make_arc_epochs( self ) -> None:

        # Creates array of values for start and end epochs of each arc. 
        self.arcEpochs = np.append( 
            np.arange( float( self.simStartEpoch ), step= self.arcLength, 
                stop= float( self.simEndEpoch ) ),
            float( self.simEndEpoch ) 
        )

    # Propagation settings creator. 
    def make_propagation_settings( 
            self, 
            dependentVariables: list= [],

            keepEnvironment: bool= False,

            importInitialStates: bool= False,
            initialStatesArray: NDArray= np.array( [] ),
        ):

        # Selects propagation level. 
        self.select_propagation_level( )

        # Bodies to propagate. 
        bodiesToPropagate = [spacecraft.name for spacecraft in self.spacecrafts]
    
        # Central bodies of propagation. 
        centralBodies = [self.frameOriginBody for _ in self.spacecrafts]

        # Spacecraft acceleration settings. 
        spacecraftAccelerationSettings = {
            spacecraft.name : {
                **self.accelerationSettings, **self.noiseSettings.get( 
                    spacecraft.name, {} ) 
                }
            for spacecraft in self.spacecrafts }

    
        # Create acceleration models. 
        acccelerationModels = propagation_setup.create_acceleration_models(
            body_system=                    self.systemOfBodies,
            selected_acceleration_per_body= spacecraftAccelerationSettings,
            bodies_to_propagate=            bodiesToPropagate,
            central_bodies=                 centralBodies
        )

        # Numerical integrator settings.
        integratorSettings = propagation_setup.integrator.runge_kutta_fixed_step(
            time_step= self.timeStep,
            coefficient_set= propagation_setup.integrator.CoefficientSets.rkf_78
        )

        # Empty list for individual arc settings. 
        propagatorSettings = [] 
        
        # Initial states. 
        if importInitialStates:
            self.spacecraftInitialStates = initialStatesArray
        else: 
            self.make_spacecraft_initial_states( )

        ### If single arc create standard translational settings. 
        if self.arcNumber == 1:
            # Create termination settings.
            terminationSettings = propagation_setup.propagator.time_termination(
                self.simEndEpoch  # sim end epoch. 
            )

            # Create propagation settings. 
            # NOTE: Multi-arc is set up to use integration results to find initial
            # State of each subsequent arc. TODO: Needs verification. 
            singleArcPropagatorSetting = propagation_setup.propagator.translational(
                central_bodies= centralBodies,
                acceleration_models= acccelerationModels,
                bodies_to_integrate= bodiesToPropagate,
                initial_states= self.spacecraftInitialStates,
                initial_time= self.simStartEpoch,
                termination_settings= terminationSettings,
                integrator_settings= integratorSettings,
                output_variables= dependentVariables,
            ) 
            
            # Updates ephemeris if triggered. 
            if keepEnvironment: 
                    singleArcPropagatorSetting.processing_settings.set_integrated_result = True

            # Saves to common "arcPropagationSettings" object.
            self.arcPropagationSettings = singleArcPropagatorSetting

        else:

            ### Checks whether importing initial states. 
            # Differs in initial state assignment and transfer_state_to_next_arc.

            # Settings per arc. 
            for arc in range(self.arcNumber):

                # Create termination settings.
                terminationSettings = propagation_setup.propagator.time_termination(
                    self.arcEpochs[ arc + 1 ] 
                )

                # Arc initial time. 
                arcInitialEpoch = self.arcEpochs[ arc ]

                # Create propagation settings. 
                # NOTE: Multi-arc is set up to use integration results to find initial
                # State of each subsequent arc. 
                if importInitialStates:
                    singleArcPropagatorSetting = propagation_setup.propagator.translational(
                        central_bodies= centralBodies,
                        acceleration_models= acccelerationModels,
                        bodies_to_integrate= bodiesToPropagate,
                        initial_states= self.spacecraftInitialStates[ arc, : ],
                        initial_time= arcInitialEpoch,
                        termination_settings= terminationSettings,
                        integrator_settings= integratorSettings,
                        output_variables= dependentVariables,
                    )
                else: 
                    singleArcPropagatorSetting = propagation_setup.propagator.translational(
                        central_bodies= centralBodies,
                        acceleration_models= acccelerationModels,
                        bodies_to_integrate= bodiesToPropagate,
                        initial_states= self.spacecraftInitialStates,
                        initial_time= arcInitialEpoch,
                        termination_settings= terminationSettings,
                        integrator_settings= integratorSettings,
                        output_variables= dependentVariables,
                    )

                propagatorSettings.append( singleArcPropagatorSetting )

            self.perArcPropSettings = propagatorSettings

            self.arcPropagationSettings = propagation_setup.propagator.multi_arc(
                single_arc_settings= propagatorSettings,
                transfer_state_to_next_arc= True
            )
        """ else:
            # Settings per arc. Now transfer state to next arc during propagation. 
            for arc in range(self.arcNumber):

                # Create termination settings.
                terminationSettings = propagation_setup.propagator.time_termination(
                    self.arcEpochs[ arc + 1 ] 
                )

                # Arc initial time. 
                arcInitialEpoch = self.arcEpochs[ arc ]

                # Create propagation settings. 
                singleArcPropagatorSetting = propagation_setup.propagator.translational(
                    central_bodies= centralBodies,
                    acceleration_models= acccelerationModels,
                    bodies_to_integrate= bodiesToPropagate,
                    initial_states= self.spacecraftInitialStates,
                    initial_time= arcInitialEpoch,
                    termination_settings= terminationSettings,
                    integrator_settings= integratorSettings,
                    output_variables= dependentVariables,
                ) 

                propagatorSettings.append( singleArcPropagatorSetting )

            self.perArcPropSettings = propagatorSettings

            self.arcPropagationSettings = propagation_setup.propagator.multi_arc(
                single_arc_settings= propagatorSettings,
                transfer_state_to_next_arc= True
            ) """

        if keepEnvironment:
            self.arcPropagationSettings.processing_settings.set_integrated_result = True

    def make_dependent_variables(
        self,
        centralBodyName: str,
        extraVariables: list[ 
            dependent_variable.SingleDependentVariableSaveSettings ] | None= None 
        ):
        '''Creates list of dependent variables. By default only adds latitude
        and longitude on the central body of the run. Additional variables must
        be fully defined according to tudatpy.dynamics.propagation_setup.dependent_variables.
        
        Args:
            mainSpacecraftName (str): Name of spacecraft to measure lat/lon of.
            centralBodyName (str): Name of central body.
            extraVariables (list[SingleDependentVariableSaveSettings]): List of additional dependent variable settings. 
        '''
        # Dependent variables list.
        dependentVariables = [
            dependent_variable.latitude(
                body= self.spacecrafts[0].name,
                central_body= centralBodyName
            ),
            dependent_variable.longitude(
                body= self.spacecrafts[0].name,
                central_body= centralBodyName
            ),
            # Accelerations on spacecraft. 
        ]
        # Add acceleration dependent variables for each spacecraft. 
        for sc in self.spacecrafts:
            dependentVariables.append(
                dependent_variable.total_acceleration(
                    body= sc.name
                )
            )
    
        if extraVariables: dependentVariables += extraVariables
    
        return dependentVariables

    

    # Dynamics propagator. 
    def propagate_global( self ):
    
        # Create dynamics simulator.
        dynamicsSimulator = simulator.create_dynamics_simulator(
            bodies= self.systemOfBodies,
            propagator_settings= self.arcPropagationSettings
        )

        # Extract state history and dependent variables
        self.propagationResults = dynamicsSimulator.propagation_results # type: ignore
        
        return self.propagationResults

    # Getter for harmonic coefficients and parameters. 
    def get_harmonic_coefficients ( self ):
        """Outputs harmonic coefficients."""

        # Gets from environment. 
        gravityField = self.systemOfBodies.get( self.frameOriginBody ).gravity_field_model

        # Checks if field is defined as spherical harmonics. 
        if not isinstance( gravityField, environment.SphericalHarmonicsGravityField):
            raise TypeError(
                f"Gravity field of central body not given as spherical harmonics"
            )

        # Isolates cosines and sines.
        cosCoefficients = gravityField.cosine_coefficients[
            :self.harmonicsMaxDegree+1 , :self.harmonicsMaxDegree+1
        ]
        sinCoefficients = gravityField.sine_coefficients[
            :self.harmonicsMaxDegree+1 , :self.harmonicsMaxDegree+1
        ]
        # Extracts gravitational parameter and reference radius. 
        gravityParameter = self.systemOfBodies.get( self.frameOriginBody ).gravitational_parameter
        referenceRadius  = gravityField.reference_radius

        ### Flattening and removal of =0 and unused degrees/orders
        # Removes cosine degree <2 and =0 coefficients. 
        cosCoefficients = np.array(cosCoefficients[1:,0:].flatten()[
            cosCoefficients[1:,0:].flatten() != 0
            ])
        # Removes sine degree <2, order <1 and =0 coefficients. 
        sinCoefficients = np.array(sinCoefficients[1:,1:].flatten()[
            sinCoefficients[1:,1:].flatten() != 0
            ])

        return cosCoefficients, sinCoefficients, gravityParameter, referenceRadius

    # Getter for states per arc. 
    def get_states( self ):
        # Number of columns in state vector. 
        states = []

        # Check whether single or multi-arc 
        if self.arcNumber > 1:
            
            # Extract single arc results.
            multiArcResults = self.propagationResults.single_arc_results

            # Extract initial state per arc state_history. 
            for arcIdx in range( self.arcNumber ):
                # Extract arc states and convert to array.  
                arcStates = result2array( multiArcResults[ arcIdx ].state_history )

                # Concatenate initial state. 
                states.append( arcStates )
        else:
            # Initial state given from single arc. 
            states = [ result2array( self.propagationResults.state_history ) ]

        self.states = states

        return states

    # Getter for initial states of each arc. 
    def get_initial_states ( self ):
        # Checks if states have been extracted. 
        if not hasattr( self, "states" ): 
            self.get_states() 

        # Number of columns in state vector. 
        numColumns = len( self.spacecrafts ) * 6

        # Empty array of initial states. 
        initialStates = np.empty( ( 0,numColumns ) )

        # Check whether single or multi-arc 
        # Extracts initial states. 
        for states in self.states:
            # Stacks. 
            initialStates = np.vstack( ( initialStates, states[0,:] ) )

        return initialStates 

    # Getter for final states of each arc. 
    def get_final_states ( self ):

        # Checks if states have been extracted. 
        if not hasattr( self, "states" ): 
            self.get_states() 

        # Number of columns in state vector. 
        numColumns = len( self.spacecrafts ) * 6

        # Empty array of initial states. 
        finalStates = np.empty( ( 0,numColumns ) )

        # Extracts initial states. 
        for states in self.states:
            # Stacks. 
            initialStates = np.vstack( ( initialStates, states[-1,:] ) )

        return finalStates 

    def make_accel_noise( 
        self, 
        baseSeed: int,
        sigma: float,
        realStart: float,
        realEnd: float,
        realStep: float,
        ):


        # Adds custom acceleration noise to each spacecraft's acceleration. 
        for i, sc in enumerate( self.spacecrafts ):
            # Creates separate rng for each spacecraft based on baseSeed. 
            rng = noiseRng( seed= baseSeed + i )
            rng.make_normal(
                startEpoch= realStart,
                endEpoch= realEnd,
                timeStep= realStep,
                sigma= sigma
            )

            self.noiseSettings[ sc.name ] = {
                sc.name: [propagation_setup.acceleration.custom_acceleration(
                                    rng.get_noise ) ]
            } 

    # Getter for specific arc propagation settings. 
    def single_arc_propagation_settings( self, arcNum:int ):
        print( len( self.perArcPropSettings ) )
        return self.perArcPropSettings[ arcNum ]

    def save_global_propagation( 
        self, 
        saveDir: str,
        filename: str | None = None ):
        """Saves the real states to a binary file using the tudat function."""

        if filename is None: filename = REALARC

        self.propagationResults.save_to_binary(
            path= saveDir + filename
        ) 

        self.save_arc_epochs( saveDir, self.propagationResults )

    def save_per_arc_propagation( self, runDir: str ):

        if self.arcNumber == 1:
            arcDir = make_folder( 
                path= runDir + ARCSFOLDER, prefix= ARCPREFIX, number= 0 )

            self.save_global_propagation( saveDir= arcDir )
        else: 
            for arcNum in range( self.arcNumber ):
            
                arcDir = make_folder( 
                    path= runDir + ARCSFOLDER, prefix= ARCPREFIX, number= arcNum )

                self.save_single_arc_propagation( arcDir= arcDir, arcNum= arcNum )
            
    def save_single_arc_propagation( self, arcDir: str, arcNum: int ):
        """Saves the propagation results of a single arc from a multi-arc propagation.

        Writes two files to fileDir:
            - 'arc_results': tudat binary file with the arc's simulation results.
            - 'arc_limits.yaml': list with the arc's [start epoch, end epoch] in seconds.

        Args:
            fileDir: Directory to save the files in. Must end with a path separator,
                e.g. 'outputs/arc_0/'.
            arcNum: Index of the arc to save in the multi-arc results.

        Raises:
            AssertionError: If the propagation results are not multi-arc.
        """

        assert isinstance( self.propagationResults, MultiArcSimulationResults )

        singleArcResults = self.propagationResults.single_arc_results[arcNum]

        # Save binary file. 
        singleArcResults.save_to_binary( # type: ignore
            path= arcDir + REALARC
        )

        self.save_arc_epochs( arcDir, singleArcResults )

    def save_arc_epochs( 
        self,
        arcDir: str,
        singleArcResults: SingleArcSimulationResults ):

        # Save arc limit epochs as list. 
        singleArcStates = result2array( singleArcResults.state_history )

        arcLimits = np.array( 
            [ singleArcStates[0,0], singleArcStates[-1,0] ] )


        np.savetxt(
            X= arcLimits,
            fname= arcDir + ARCBOUNDS,
            fmt= "%.2f"
        )

