### OBSERVATION CLASS FILE ###
# This file defines the parent class for observations. 

### Library imports. 
from typing import Sequence, MutableSequence
import numpy as np
from numpy.typing import NDArray

### Local imports.
from src.bodies.bodies import spacecraft, groundStation, body
from src.environment.environment import environmentClass

### Tudat imports. 
from tudatpy import estimation
from tudatpy.estimation.observations_setup import \
    random_noise, observations_wrapper
from tudatpy.estimation.observations_setup.observations_simulation_settings import \
    tabulated_simulation_settings, create_observation_simulators

from tudatpy.estimation.observations import ObservationCollection
from tudatpy.estimation.observations.observations_processing import \
    observation_parser

from tudatpy.estimation.observable_models_setup.model_settings import ObservableType, ObservationModelSettings
from tudatpy.estimation.observable_models_setup.links import LinkEndType, LinkDefinition
from tudatpy.estimation.observable_models_setup import links

from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.estimation.observable_models_setup import light_time_corrections



# Merges a list of observation classes.  
def merge_observations(
        observationList: list[ observationsClass ]
    ) -> observationsClass :
    """Merges separate observation classes into a single one."""

    # Empty list of merged attributes. 
    mergedLinkGroups        = []
    mergedObservationTypes  = []
    mergedLinkDefinitions   = []
    mergedModelSettings     = []
    mergedSimulatorSettings = []
    mergedIntervals         = []

    for observation in observationList:

        # Merges link groups.
        mergedLinkGroups.extend( observation.linkGroups )

        # Creates a list of observation types to match number of links.
        mergedObservationTypes.extend( 
            [ observation.observationType[0] ] * len( observation.linkDefinitions ) )

        # Merges link definitions.
        mergedLinkDefinitions.extend( observation.linkDefinitions )

        # Merges model and simulator settings and simulators. 
        mergedModelSettings.extend( observation.observationModelSettings )
        mergedSimulatorSettings.extend( observation.observationSimulatorSettings )

        # Merges intervals. 
        mergedIntervals.append( observation.intervals )

    # Initializes merged observations class. 
    mergedObservations = observationsClass(
        linkGroups= mergedLinkGroups,
        intervals= mergedIntervals,

        environmentReal= observationList[0].environmentReal,
        uniqueObservationType= False
    )

    # Overwrites observation type. 
    mergedObservations.observationType = mergedObservationTypes

    # Overwrites link definitions.
    mergedObservations.linkDefinitions = mergedLinkDefinitions

    # Overwrites simulator and model settings. 
    mergedObservations.observationModelSettings     = mergedModelSettings
    mergedObservations.observationSimulatorSettings = mergedSimulatorSettings

    # Creates simulator for merged observations.
    mergedObservations.make_simulator()

    # Outputs merged observations class. 
    return mergedObservations 

# Checks for ground station link ends. 
def check_ground_station ( linkEnd: body, linkEndType:LinkEndType, linkEndIds: dict ) -> dict:
    """Checks whether the link end is a ground station."""
    if isinstance( linkEnd, groundStation ):
        linkEndIds[ linkEndType ] = estimation.observable_models_setup.links.body_reference_point_link_end_id( 
            linkEnd.parentBody, linkEnd.name
        )
    else:
        linkEndIds[ linkEndType ] = estimation.observable_models_setup.links.body_origin_link_end_id( 
            linkEnd.name
        )
    return linkEndIds


class observationsClass ():
    # Type of observation.
    observationType: list[ ObservableType ]

    def __init__(
        self,
        # TODO: Rework of observations class. 
        # Takes only real environment, links and sigma (as a default).
        # Offspring classes have their own unique attributes initialized 
        # like connection bands for doppler. 
        environmentReal: environmentClass,
        linkGroups: Sequence[Sequence[body]],
        intervals: Sequence[ float ] | float,

        epochMargin: float= 1*60**2,
        noiseSigma: float= 0,
        weightSigma: float= 0,
        
        uniqueObservationType: bool= True,

        name: str= ""
        ) -> None:
        
        # Real environment attribute. 
        self.environmentReal = environmentReal
        # Sets interval between observations. 
        # TODO: This is a bad way to do this. Should have the possibility to 
        # choose an observation interval that differs from propagation. 
        self.intervals = intervals
        

        # Initiates observation times from single or list of observation intervals. 
        if uniqueObservationType:
            assert isinstance( intervals, float )
            self.times = np.arange(
                float( self.environmentReal.simStartEpoch ) + epochMargin,
                step= intervals,
                stop= float( self.environmentReal.simEndEpoch ) - epochMargin
            )
        else: 
            assert intervals is Sequence[ float ]
            # Empty list of observation times. 
            self.times = []
            # Array of times for each observable. 
            for interval in intervals:
                self.times.append( np.arange(
                float( self.environmentReal.simStartEpoch ) + epochMargin,
                step= interval,
                stop= float( self.environmentReal.simEndEpoch ) - epochMargin
            ) )
        
        self.linkGroups = linkGroups
        self.noiseSigma = noiseSigma
        self.weightSigma = weightSigma              # Differs from noise. 

        self.name       = name
        self.uniqueObservationType = uniqueObservationType

        # Empty list of simulator settings. 
        self.observationSimulatorSettings = []
        
    def initial_setup( self ):

        # Initializes the observation object. 
        self.make_link_definitions()
        self.make_model_settings()
        self.make_simulation_settings()
       
        
    def make_link_definitions( self ) -> None:

        # Emtpy link end IDs dictionary. 
        linkEndIds = dict()
        # Empty link definition list.
        linkDefinitions = []

        # Iterates through lists of link Ends (groups). 
        for groupIndex in range( len( self.linkGroups ) ):
            
            # Checks number of link ends.
            if len( self.linkGroups[groupIndex] ) > 2:
                # Sets transmitter.
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][0],
                    linkEndType= LinkEndType.transmitter,
                    linkEndIds= linkEndIds
                ) 
                # Sets intermediate ends as retransmitters. 
                for retransmitterLinks in self.linkGroups[groupIndex][1:-1]:
                    linkEndIds = check_ground_station(
                        linkEnd= retransmitterLinks,
                        linkEndType= LinkEndType.retransmitter,
                        linkEndIds= linkEndIds
                    )
                # Sets receiver. 
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][-1],
                    linkEndType= LinkEndType.receiver,
                    linkEndIds= linkEndIds
                )
            else: # Sets link end Ids for a one-way link.
                # Sets transmitter.
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][0],
                    linkEndType= LinkEndType.transmitter,
                    linkEndIds= linkEndIds
                )
                # Sets receiver. 
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][-1],
                    linkEndType= LinkEndType.receiver,
                    linkEndIds= linkEndIds
                )
                
            # Link definition list. 
            linkDefinitions.append( estimation.observable_models_setup.links.link_definition( linkEndIds ) )

        self.linkEndsDict       = linkEndIds

        self.linkDefinitions    = linkDefinitions

    # Defined for each different observation model. 
    def make_model_settings( self ) -> None: 

        # Generalized observation model settings. 
        self.observationModelSettings : Sequence[ObservationModelSettings]

    # Makes observations simulator.
    def make_simulator( self ): 

        # Create observational simulator. 
        self.observationSimulator = create_observation_simulators(
            observation_settings= self.observationModelSettings,
            bodies= self.environmentReal.systemOfBodies
        )

    # Makes observation simulation settings. Needs observation model settings. 
    def make_simulation_settings( self ):

        # Empty light time corrections settings. 
        # NOTE: As of now unused. 
        lightTimeCorrectionSettings = []
    
        # Adds tabulated observation simulator settings for each link.
        if len( self.observationType ) > 1:
            for typeIndex, linkDefinition in enumerate( self.linkDefinitions ):
                self.observationSimulatorSettings.append( tabulated_simulation_settings(
                    observable_type= self.observationType[typeIndex],
                    link_ends= linkDefinition,
                    simulation_times= self.times[ typeIndex ], # type: ignore (Float == time)
                    )
                )
        else:
            for linkDefinition in self.linkDefinitions:
                
                self.observationSimulatorSettings.append( tabulated_simulation_settings(
                    observable_type= self.observationType[0],
                    link_ends= linkDefinition,
                    simulation_times= self.times, # type: ignore (Float == time)
                    )
                )

        # NOTE: The following snippet is commented out as it may not be needed.
        # Previously it solved an issue with the ground-stations causing
        # light-time correction errors that crashed the estimation. 
        # Left here "just in case". 
        """ for observationType in self.linkEndsPerObservableType:
            for linkEndIndex in range( len( self.linkEndsPerObservableType[observationType] ) ):
                # Extracts transmitter name.
                transmitterBody = self.linkEndsPerObservableType[observationType][linkEndIndex].link_end_id(
                    link_end_type= links.LinkEndType.transmitter ).body_name
                
                # If transmitter is Earth, sets reference link to receiver. 
                if transmitterBody == "Earth": referenceLink = LinkEndType.receiver
                else: referenceLink = LinkEndType.transmitter
    
                self.observationSimulatorSettings.append( tabulated_simulation_settings(
                    observable_type= self.observationType,
                    link_ends= self.linkEndsPerObservableType[observationType][linkEndIndex],
                    simulation_times= self.times, # type: ignore (Float == time)
                    # Depending on ground station link end chooses receiver or transmitter. 
                    reference_link_end_type= referenceLink
        ) ) """

    # Adds observation noise settings. 
    def make_simulator_settings_noise( self ):

        # Iterates through simulator settings and adds noise to matching observation types.
        # NOTE: This only works for isolated observations. In merged observations
        # there will be issues if multiple observationTypes are present. 
        for currentLinkDefinition in self.linkDefinitions:
            random_noise.add_gaussian_noise_to_observable_for_link_ends(
                observation_simulation_settings_list= self.observationSimulatorSettings,
                noise_amplitude= self.noiseSigma,
                observable_type= self.observationType[0],
                link_definition= currentLinkDefinition
            )

    # Sets ancillary settings. 
    def make_simulator_settings_ancillary(
        self,
        ancillarySettings
    ) -> None: 

        # Sweeps through types and adds ancillary to matching settings. 
        for settings in self.observationSimulatorSettings:
            settings.ancillary_settings = ancillarySettings

    # Simulates observations. 
    def simulate_observation( self ) -> ObservationCollection:
        """Simulates observations provided simulator and its settings have been
        previously created."""

        self.simulatedObservations = observations_wrapper.simulate_observations(
            simulation_settings= self.observationSimulatorSettings,
            observation_simulators= self.observationSimulator,
            bodies= self.environmentReal.systemOfBodies
        )

        return self.simulatedObservations

    # Set new noise sigma.
    def set_noise_sigma( self, noiseSigma: float ): 
        # Sets new value.
        self.noiseSigma = noiseSigma

        # Re-sets simulator noise settings. 
        self.make_simulator_settings_noise() 

    # Returns array of observation values and epochs. 
    def get_observations( 
        self,
        observableTypeVector: Sequence[ ObservableType ]= [],
        transmitterVector: list[ body ] = [] ):

        """Extracts observations from the observations collections. Returns a 
        tuple with the values and epochs (In SI relative to observation type).

        Args:
        - self (self)
        - obsevableTypeVector (list[ObservableType]): Optional input for vector 
        of observable types to extract observations from.

        Returns:
        - values (list[NDArray]): List of values of the observations.
        - epochs (list[list[float]]): List of epochs of the observations."""

        # Uses input type vector if passed.
        if observableTypeVector:
            # Observable parser.
            parser = observation_parser(
                observable_type_vector= observableTypeVector )
        else:
            parser = observation_parser( 
                observable_type_vector= self.observationType )
        
        # Extracts observation values and epochs. 
        listOfValues, listOfEpochs = self.simulatedObservations.get_observations_and_times(
            parser
        )

        return listOfValues, listOfEpochs


        
            
        

        

        

